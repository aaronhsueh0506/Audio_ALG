/* Align-ULCNet PCM stream: everything. No <stdio.h>, no malloc/calloc/posix_memalign anywhere
 * in this TU -- it links into a NO_STDIO target. See ulcnet_stream.h for the public contract. */

#include "ulcnet_stream.h"

#include "audio_stft.h"
#include "fft_wrapper.h"
#include "utility/mem_align.h"
#include "utility/simd_kernels.h"
#include "stream_mem.h"
#include "stream_run.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Largest accepted |sample| of a PCM entry (2^112) and |bin| of a spectrum entry (FLT_MAX), as IEEE bits. */
#define PCM_LIMIT_BITS 0x77800000u
#define BIN_LIMIT_BITS 0x7F7FFFFFu

struct UlcnetStream {
    UlcnetGrid grid;

    /* fft, stft_err, stft_far, istft and the scratch: the PCM half, NULL in a freq_only stream. */
    FftHandle *fft;     /* shared by stft_err / stft_far / istft */
    AcStft    *stft_err;
    AcStft    *stft_far;
    AcIstft   *istft;
    UlcnetPrepost *prepost;

    /* Per-call scratch, one slab: err_re / err_im [N * n_bins] (this call's error spectrum, the source of every
     * identity frame), events [N] (N > 1 only: 1 = alignment-event hop), then the PCM half: far_re / far_im
     * [n_bins] (one far frame), enh_re / enh_im [N * n_bins], hop_out [hop]. */
    float *err_re;
    float *err_im;
    int   *events;
    float *far_re;
    float *far_im;
    float *enh_re;
    float *enh_im;
    float *hop_out;

    int open;                    /* 1: a job is out, post_process validates its heads */
    int pending;                 /* 1: a pre_process succeeded and the post_process is due (a bypass hop included) */
    int prev_solid;              /* solid of the previous hop; 1 after init and reset */
    unsigned reprime_remaining;  /* identity hops still owed after an alignment-edge restart */
};

typedef struct UlcnetStreamLayout {
    UlcnetStream *self;
    void *fft_mem;
    void *stft_err_mem;
    void *stft_far_mem;
    void *istft_mem;
    size_t stft_bytes;   /* the STFT and ISTFT regions, which borrow the FFT handle */
    size_t istft_bytes;
    void *prepost_mem;
    size_t prepost_bytes;
    void *scratch_mem;   /* the per-call scratch slab, carved for both families */
} UlcnetStreamLayout;

static int cfg_valid(const UlcnetStreamConfig *cfg) {
    if (!cfg) return 0;
    if (ulcnet_grid_validate(&cfg->grid) != ULCNET_GRID_OK) return 0;
    return 1;
}

/* The framing config both the layout and init use: the stream's one FFT handle is borrowed when `fft` is non-NULL; the
 * regions are sized with `fft` NULL less the FFT table (stream_borrowed_fft_size()). */
static void stft_config(AcStftConfig *scfg, int n_fft, FftHandle *fft) {
    ac_stft_config_default(scfg, n_fft);
    scfg->ola = AC_OLA_ACCUMULATE;
    scfg->fft = fft;
}

/* One carve walk: sizing (base == NULL, *out pointers stay NULL) or carving; *total must match across both with one cfg.
 * -1 on a bad config or an overflowing carve. Order (bump LAYOUT_VERSION and build_flags_hash on a change): self, fft,
 * stft_err, stft_far, istft, prepost, scratch; cfg.freq_only: self, prepost, scratch. */
static int stream_layout(const UlcnetStreamConfig *cfg, unsigned char *base, UlcnetStreamLayout *out,
                         size_t *total) {
    size_t cursor = 0;
    void *ptr;
    AcStftConfig scfg;
    UlcnetPrepostConfig pcfg;
    size_t pp_bytes, fft_bytes, scratch_bytes, scratch_units;
    size_t hop, plane;

    if (!cfg || !out || !total || !cfg_valid(cfg)) return -1;
    memset(out, 0, sizeof(*out));
    hop = (size_t)cfg->grid.hop;
    plane = (size_t)cfg->grid.frames_per_call * (size_t)cfg->grid.n_bins;

    if (stream_carve(base, &cursor, sizeof(UlcnetStream), &ptr) != 0) return -1;
    out->self = (UlcnetStream *)ptr;

    if (!cfg->freq_only) {
        fft_bytes = fft_get_mem_size(cfg->grid.n_fft);
        if (fft_bytes == 0 || stream_carve(base, &cursor, fft_bytes, &ptr) != 0) return -1;
        out->fft_mem = ptr;

        /* The framing objects borrow the stream's FFT: their regions are the own-FFT sizes less the FFT field. */
        stft_config(&scfg, cfg->grid.n_fft, NULL);
        out->stft_bytes = stream_borrowed_fft_size(ac_stft_get_mem_size(&scfg), cfg->grid.n_fft);
        out->istft_bytes = stream_borrowed_fft_size(ac_istft_get_mem_size(&scfg), cfg->grid.n_fft);
        if (out->stft_bytes == 0 || out->istft_bytes == 0) return -1;

        if (stream_carve(base, &cursor, out->stft_bytes, &ptr) != 0) return -1;
        out->stft_err_mem = ptr;
        if (stream_carve(base, &cursor, out->stft_bytes, &ptr) != 0) return -1;
        out->stft_far_mem = ptr;
        if (stream_carve(base, &cursor, out->istft_bytes, &ptr) != 0) return -1;
        out->istft_mem = ptr;
    }

    if (ulcnet_prepost_config_defaults(&pcfg, &cfg->grid) != 0) return -1;
    pp_bytes = ulcnet_prepost_get_mem_size(&pcfg);
    if (pp_bytes == 0 || stream_carve(base, &cursor, pp_bytes, &ptr) != 0) return -1;
    out->prepost_mem = ptr;
    out->prepost_bytes = pp_bytes;

    /* err_re, err_im [N * n_bins] + events [N] (N > 1 only), then for the PCM half far_re, far_im [n_bins],
     * enh_re, enh_im [N * n_bins], hop_out [hop]: one slab, only its base is part of the pool ABI. */
    scratch_units = ck_add_size(ck_mul_size(2u, plane), ulcnet_prepost_frame_reset_elements(&cfg->grid));
    if (!cfg->freq_only) {
        scratch_units = ck_add_size(scratch_units,
                                    ck_add_size(ck_add_size(ck_mul_size(2u, (size_t)cfg->grid.n_bins),
                                                            ck_mul_size(2u, plane)), hop));
    }
    scratch_bytes = ck_mul_size(scratch_units, sizeof(float));
    if (MEM_SIZE_INVALID(scratch_bytes) || stream_carve(base, &cursor, scratch_bytes, &ptr) != 0) return -1;
    out->scratch_mem = ptr;

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}

static uint32_t build_hash(const UlcnetStreamConfig *cfg) {
    uint32_t h = AC_FNV1A_SEED;
    const UlcnetGrid *g = &cfg->grid;
    h = stream_fnv1a_u32(h, (uint32_t)g->sample_rate);
    h = stream_fnv1a_u32(h, (uint32_t)g->n_fft);
    h = stream_fnv1a_u32(h, (uint32_t)g->hop);
    h = stream_fnv1a_u32(h, (uint32_t)g->n_bins);
    h = stream_fnv1a_u32(h, (uint32_t)g->delay_depth);
    h = stream_fnv1a_u32(h, (uint32_t)g->frames_per_call);
    h = stream_fnv1a_u32(h, (uint32_t)ULCNET_STREAM_LAYOUT_VERSION);
    h = stream_fnv1a_u32(h, (uint32_t)ULCNET_PREPOST_CARVE_VERSION);
    h = stream_fnv1a_u32(h, cfg->freq_only ? 1u : 0u);
    return ac_memreq_abi_hash(h);
}

int ulcnet_stream_get_mem_size(const UlcnetStreamConfig *cfg, StreamPoolDesc *desc) {
    UlcnetStreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg)) return -1;
    if (stream_layout(cfg, NULL, &layout, &total) != 0) return -1;

    memset(desc, 0, sizeof(*desc));
    desc->descriptor_version = STREAM_POOL_DESC_VERSION;
    desc->layout_version = ULCNET_STREAM_LAYOUT_VERSION;
    desc->build_flags_hash = build_hash(cfg);
    desc->alignment = ULCNET_STREAM_ALIGNMENT;
    desc->bytes = (uint64_t)total;
    return 0;
}

/* Constructs every carved object; NULL leaves no valid instance. Called after stream_layout() and the caller's
 * descriptor / size / alignment checks. */
static UlcnetStream *finish_init(const UlcnetStreamConfig *cfg, const UlcnetStreamLayout *layout) {
    UlcnetStream *s = layout->self;
    AcStftConfig scfg;
    UlcnetPrepostConfig pcfg;
    size_t n_bins, plane;
    float *tail;

    s->grid = cfg->grid;
    s->prev_solid = 1;

    if (!cfg->freq_only) {
        s->fft = fft_init(layout->fft_mem, fft_get_mem_size(cfg->grid.n_fft), cfg->grid.n_fft);
        if (!s->fft) return NULL;

        stft_config(&scfg, cfg->grid.n_fft, s->fft);
        if (ac_stft_get_mem_size(&scfg) != layout->stft_bytes || ac_istft_get_mem_size(&scfg) != layout->istft_bytes)
            return NULL;

        s->stft_err = ac_stft_init(layout->stft_err_mem, layout->stft_bytes, &scfg);
        if (!s->stft_err) return NULL;

        s->stft_far = ac_stft_init(layout->stft_far_mem, layout->stft_bytes, &scfg);
        if (!s->stft_far) return NULL;

        s->istft = ac_istft_init(layout->istft_mem, layout->istft_bytes, &scfg);
        if (!s->istft) return NULL;
    }

    if (ulcnet_prepost_config_defaults(&pcfg, &cfg->grid) != 0) return NULL;
    s->prepost = ulcnet_prepost_init(&pcfg, layout->prepost_mem, layout->prepost_bytes);
    if (!s->prepost) return NULL;

    n_bins = (size_t)cfg->grid.n_bins;
    plane = (size_t)cfg->grid.frames_per_call * n_bins;
    s->err_re = (float *)layout->scratch_mem;
    s->err_im = s->err_re + plane;
    tail = s->err_im + plane;
    if (cfg->grid.frames_per_call > 1) {
        s->events = (int *)tail;
        tail = (float *)(s->events + cfg->grid.frames_per_call);
    }
    if (!cfg->freq_only) {
        s->far_re = tail;
        s->far_im = s->far_re + n_bins;
        s->enh_re = s->far_im + n_bins;
        s->enh_im = s->enh_re + plane;
        s->hop_out = s->enh_im + plane;
    }

    return s;
}

UlcnetStream *ulcnet_stream_init(const UlcnetStreamConfig *cfg, void *pool, size_t pool_bytes,
                                 const StreamPoolDesc *desc) {
    StreamPoolDesc own;
    UlcnetStreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg)) return NULL;
    if (ulcnet_stream_get_mem_size(cfg, &own) != 0) return NULL;
    if (!stream_pool_desc_equal(desc, &own) || stream_pool_check(pool, pool_bytes, &own) != 0) return NULL;

    memset(pool, 0, (size_t)own.bytes);
    if (stream_layout(cfg, (unsigned char *)pool, &layout, &total) != 0) return NULL;
    if (total != (size_t)own.bytes) return NULL;   /* sizing/carve agreement */

    return finish_init(cfg, &layout);
}

void ulcnet_stream_reset(UlcnetStream *s) {
    if (!s) return;
    if (s->stft_err) {   /* a freq_only stream has no framing */
        ac_stft_reset(s->stft_err);
        ac_stft_reset(s->stft_far);
        ac_istft_reset(s->istft);
    }
    ulcnet_prepost_reset(s->prepost);
    s->open = 0;
    s->pending = 0;
    s->reprime_remaining = 0;
    s->prev_solid = 1;   /* the next hop reads like the first hop after init: no rising edge */
}

unsigned int ulcnet_stream_state_generation(const UlcnetStream *s) {
    return s ? ulcnet_prepost_state_generation(s->prepost) : 0u;
}

/* The edge rule of one hop: a new alignment generation, or `solid` turning true after a hop where it was false.
 * prev_solid is 1 after init and reset, so a first hop only restarts on `changed`. */
static int is_edge(const UlcnetStream *s, UlcnetStreamEvent ev) {
    return ev.changed || (!s->prev_solid && ev.solid);
}

/* Before the call's analysis. N == 1: an edge restarts the model only (state, generation, reprime) and a pending
 * reprime hop makes the call a bypass (returns 1). N > 1: events[k] = the edge rule per hop, with no restart (the graph
 * resets and bypasses an event hop); returns 0. */
static int begin_call(UlcnetStream *s, const UlcnetStreamEvent *events) {
    const int n = s->grid.frames_per_call;
    int k;

    if (n == 1) {
        const int edge = is_edge(s, events[0]);
        s->prev_solid = events[0].solid;
        if (edge) {
            ulcnet_prepost_reset(s->prepost);
            s->reprime_remaining = ULCNET_STREAM_REPRIME_FRAMES;
        }
        if (s->reprime_remaining > 0) {
            s->reprime_remaining--;
            return 1;
        }
        return 0;
    }
    for (k = 0; k < n; ++k) {
        s->events[k] = is_edge(s, events[k]);
        s->prev_solid = events[k].solid;
    }
    return 0;
}

/* Opens the call after its last pre_frame: the views of the job (SUBMIT), or a zeroed io for a bypass hop. */
static int open_call(UlcnetStream *s, int bypass, UlcnetHopIO *io) {
    s->pending = 1;
    if (bypass) {
        memset(io, 0, sizeof(*io));
        io->action = STREAM_WORK_BYPASS;
        return 1;
    }
    if (ulcnet_prepost_views(s->prepost, &io->inputs, &io->outputs) != 0) {
        s->pending = 0;
        return STREAM_ERR_CONTRACT;
    }
    io->action = STREAM_WORK_SUBMIT;
    io->state_generation = ulcnet_prepost_state_generation(s->prepost);
    s->open = 1;
    return 1;
}

/* pre_frame of frame k: its error spectrum is in err_re / err_im, the far spectrum is fr / fi. */
static int pre_frame(UlcnetStream *s, int k, const float *fr, const float *fi) {
    const size_t o = (size_t)k * (size_t)s->grid.n_bins;
    const int event = s->events ? s->events[k] : 0;
    return ulcnet_prepost_pre_frame(s->prepost, k, s->err_re + o, s->err_im + o, fr, fi, event) == ULCNET_PREPOST_OK;
}

/* Closes the call: out_re / out_im (N * n_bins each) get the enhanced frames of a good run, else the error spectrum of
 * every frame. Every post_frame completes before the caller emits anything, so a bad frame k turns all frames
 * identity with one restart. A bypass call has no job: its ai_rc is not read. */
static void close_call(UlcnetStream *s, int ai_rc, float *out_re, float *out_im) {
    const size_t nb = (size_t)s->grid.n_bins;
    const int n = s->grid.frames_per_call;
    int ok = 0;
    int k;

    if (s->open) {
        if (ai_rc == STREAM_RUN_OK) {
            if (ulcnet_prepost_validate_run(s->prepost) == ULCNET_PREPOST_OK) {
                ok = 1;
                for (k = 0; ok && k < n; ++k) {
                    const size_t o = (size_t)k * nb;
                    if (s->events && s->events[k]) {
                        memcpy(out_re + o, s->err_re + o, nb * sizeof(float));
                        memcpy(out_im + o, s->err_im + o, nb * sizeof(float));
                    } else {
                        ok = ulcnet_prepost_post_frame(s->prepost, k, out_re + o, out_im + o) == ULCNET_PREPOST_OK;
                    }
                }
                if (!ok) ulcnet_prepost_zero_state(s->prepost);
            }
        } else {
            /* An event hop restarts the model in the graph; without the run, restart it here. */
            int restart = ai_rc != STREAM_RUN_NOT_STARTED;
            for (k = 0; !restart && s->events && k < n; ++k) restart = s->events[k] != 0;
            if (restart) ulcnet_prepost_zero_state(s->prepost);
        }
    }
    if (!ok) {
        memcpy(out_re, s->err_re, (size_t)n * nb * sizeof(float));
        memcpy(out_im, s->err_im, (size_t)n * nb * sizeof(float));
    }
    s->open = 0;
    s->pending = 0;
}

int ulcnet_stream_pre_process(UlcnetStream *s, const float *err_in, const float *far_in, const UlcnetStreamEvent *events,
                              UlcnetHopIO *io) {
    size_t hop, nb, n;
    int k, bypass;

    if (!s || !err_in || !far_in || !events || !io || !s->stft_err || s->pending) return STREAM_ERR_CONTRACT;
    hop = (size_t)s->grid.hop;
    nb = (size_t)s->grid.n_bins;
    n = (size_t)s->grid.frames_per_call;
    if (!stream_plane_within(err_in, n * hop, PCM_LIMIT_BITS) || !stream_plane_within(far_in, n * hop, PCM_LIMIT_BITS))
        return STREAM_ERR_RANGE;

    bypass = begin_call(s, events);
    for (k = 0; k < s->grid.frames_per_call; ++k) {
        /* err_in and far_in are read once here and not stored. */
        ac_stft_push_planar(s->stft_err, err_in + (size_t)k * hop, s->err_re + (size_t)k * nb, s->err_im + (size_t)k * nb);
        ac_stft_push_planar(s->stft_far, far_in + (size_t)k * hop, s->far_re, s->far_im);
        if (!bypass && !pre_frame(s, k, s->far_re, s->far_im)) return STREAM_ERR_CONTRACT;
    }
    return open_call(s, bypass, io);
}

int ulcnet_stream_post_process(UlcnetStream *s, int ai_rc, int16_t *pcm_out) {
    size_t nb;
    int hop, k;

    if (!s || !pcm_out || !s->istft || !s->pending) return STREAM_ERR_CONTRACT;
    hop = s->grid.hop;
    nb = (size_t)s->grid.n_bins;
    close_call(s, ai_rc, s->enh_re, s->enh_im);   /* all N frames before the first synthesis */

    /* AC_OLA_ACCUMULATE always emits a full hop with no first-push suppression: the first real hop out of a fresh
     * init/reset/reprime is the model's actual half-window synthesis result (may be non-zero), not forced silence. */
    for (k = 0; k < s->grid.frames_per_call; ++k) {
        ac_istft_push_planar(s->istft, s->enh_re + (size_t)k * nb, s->enh_im + (size_t)k * nb, s->hop_out);
        sk_clip_scale_to_s16_arr(pcm_out + (size_t)k * (size_t)hop, s->hop_out, hop);
    }
    return 1;
}

int ulcnet_stream_pre_process_freq(UlcnetStream *s, const float *err_re, const float *err_im, const float *far_re,
                                   const float *far_im, const UlcnetStreamEvent *events, UlcnetHopIO *io) {
    size_t plane, nb;
    int k, bypass;

    if (!s || !err_re || !err_im || !far_re || !far_im || !events || !io || s->pending) return STREAM_ERR_CONTRACT;
    nb = (size_t)s->grid.n_bins;
    plane = (size_t)s->grid.frames_per_call * nb;
    if (!stream_planes_within(err_re, err_im, far_re, far_im, plane, BIN_LIMIT_BITS)) return STREAM_ERR_RANGE;

    bypass = begin_call(s, events);
    memcpy(s->err_re, err_re, plane * sizeof(float));
    memcpy(s->err_im, err_im, plane * sizeof(float));
    for (k = 0; !bypass && k < s->grid.frames_per_call; ++k)
        if (!pre_frame(s, k, far_re + (size_t)k * nb, far_im + (size_t)k * nb)) return STREAM_ERR_CONTRACT;
    return open_call(s, bypass, io);
}

int ulcnet_stream_post_process_freq(UlcnetStream *s, int ai_rc, float *re, float *im) {
    if (!s || !re || !im || !s->pending) return STREAM_ERR_CONTRACT;
    close_call(s, ai_rc, re, im);
    return 1;
}
