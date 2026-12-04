/* DeepVQE-S PCM stream: everything. No <stdio.h>, no malloc/calloc/posix_memalign anywhere in
 * this TU -- it links into a NO_STDIO target. See deepvqe_stream.h for the public contract. */

#include "deepvqe_stream.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "audio_stft.h"
#include "fft_wrapper.h"
#include "utility/mem_align.h"
#include "utility/simd_kernels.h"
#include "stream_mem.h"
#include "stream_run.h"

/* Largest accepted |bin| of a _freq input plane, as IEEE bits (FLT_MAX): a NaN, an Inf or anything beyond is refused. */
#define BIN_LIMIT_BITS 0x7F7FFFFFu

struct DeepVqeStream {
    DeepVqeGrid grid;

    /* fft, stft_mic, stft_far, istft and the scratch: the PCM half, NULL in a freq_only stream. */
    FftHandle *fft;     /* shared by stft_mic / stft_far / istft */
    AcStft    *stft_mic;
    AcStft    *stft_far;
    AcIstft   *istft;
    DeepVqePrepost *prepost;

    /* Raw mic spectra of the open call [N * n_bins], kept from pre to post for the CCM (both families). */
    float *mic_re;
    float *mic_im;

    /* PCM scratch, one slab: mic_f / far_f / hop_out [hop], far_re / far_im [n_bins], enh_re / enh_im [N * n_bins]. */
    float *mic_f;
    float *far_f;
    float *hop_out;
    float *far_re;
    float *far_im;
    float *enh_re;
    float *enh_im;

    int open;    /* 1: a job is out, post_process validates its heads */
    int pending; /* 1: a pre_process succeeded and the post_process is due */
};

typedef struct DeepVqeStreamLayout {
    DeepVqeStream *self;
    void *fft_mem;
    void *stft_mic_mem;
    void *stft_far_mem;
    void *istft_mem;
    size_t stft_bytes;   /* the STFT and ISTFT regions, which borrow the FFT handle */
    size_t istft_bytes;
    void *prepost_mem;
    size_t prepost_bytes;
    void *stage_mem;     /* the raw mic spectra of one call */
    void *scratch_mem;   /* the PCM scratch slab */
} DeepVqeStreamLayout;

/* -1: inconsistent (some but not all of cfg->state[]/state_elements[] set, or a single entry with
 * a non-NULL pointer and a zero count or vice versa). 0: none registered (the accelerator owns
 * its own state copy). 1: all sixteen registered. */
static int state_mode(const DeepVqeStreamConfig *cfg) {
    int i, any_set = 0, any_unset = 0;
    for (i = 0; i < DEEPVQE_STATE_COUNT; ++i) {
        int set = cfg->state[i] != NULL && cfg->state_elements[i] != 0;
        int unset = cfg->state[i] == NULL && cfg->state_elements[i] == 0;
        if (!set && !unset) return -1;   /* pointer/count mismatch on this one entry */
        if (set) any_set = 1;
        if (unset) any_unset = 1;
    }
    if (any_set && any_unset) return -1;   /* mixed across entries */
    return any_set ? 1 : 0;
}

static int cfg_valid(const DeepVqeStreamConfig *cfg) {
    if (!cfg) return 0;
    if (deepvqe_grid_validate(&cfg->grid) != DEEPVQE_GRID_OK) return 0;
    if (state_mode(cfg) < 0) return 0;
    return 1;
}

/* One carve walk: sizing (base == NULL, *out pointers stay NULL) or carving; *total must match across both with one cfg.
 * -1 on a bad config or an overflowing carve. Order (bump LAYOUT_VERSION and build_flags_hash on a change): self, fft,
 * stft_mic, stft_far, istft, prepost, stage, scratch; cfg.freq_only: self, prepost, stage. */
static int deepvqe_stream_layout(const DeepVqeStreamConfig *cfg, unsigned char *base,
                                 DeepVqeStreamLayout *out, size_t *total) {
    size_t cursor = 0;
    void *ptr;
    AcStftConfig scfg;
    DeepVqePrepostConfig pcfg;
    size_t pp_bytes, fft_bytes, scratch_bytes;
    size_t hop, n_bins, plane;
    int i;

    if (!cfg || !out || !total || !cfg_valid(cfg)) return -1;
    memset(out, 0, sizeof(*out));
    hop = (size_t)cfg->grid.hop;
    n_bins = (size_t)cfg->grid.n_bins;
    plane = ck_mul_size((size_t)cfg->grid.frames_per_call, n_bins);

    if (stream_carve(base, &cursor, sizeof(DeepVqeStream), &ptr) != 0) return -1;
    out->self = (DeepVqeStream *)ptr;

    if (!cfg->freq_only) {
        fft_bytes = fft_get_mem_size(cfg->grid.n_fft);
        if (fft_bytes == 0 || stream_carve(base, &cursor, fft_bytes, &ptr) != 0) return -1;
        out->fft_mem = ptr;

        /* The framing objects borrow the stream's FFT: their regions are the own-FFT sizes less the FFT field. */
        ac_stft_config_default(&scfg, cfg->grid.n_fft);
        scfg.ola = AC_OLA_ACCUMULATE;
        out->stft_bytes = stream_borrowed_fft_size(ac_stft_get_mem_size(&scfg), cfg->grid.n_fft);
        out->istft_bytes = stream_borrowed_fft_size(ac_istft_get_mem_size(&scfg), cfg->grid.n_fft);
        if (out->stft_bytes == 0 || out->istft_bytes == 0) return -1;

        if (stream_carve(base, &cursor, out->stft_bytes, &ptr) != 0) return -1;
        out->stft_mic_mem = ptr;
        if (stream_carve(base, &cursor, out->stft_bytes, &ptr) != 0) return -1;
        out->stft_far_mem = ptr;
        if (stream_carve(base, &cursor, out->istft_bytes, &ptr) != 0) return -1;
        out->istft_mem = ptr;
    }

    if (deepvqe_prepost_config_defaults(&pcfg, &cfg->grid) != 0) return -1;
    for (i = 0; i < DEEPVQE_STATE_COUNT; ++i) {
        pcfg.state[i] = cfg->state[i];
        pcfg.state_elements[i] = cfg->state_elements[i];
    }
    pp_bytes = deepvqe_prepost_get_mem_size(&pcfg);
    if (pp_bytes == 0 || stream_carve(base, &cursor, pp_bytes, &ptr) != 0) return -1;
    out->prepost_mem = ptr;
    out->prepost_bytes = pp_bytes;

    /* mic_re, mic_im [N * n_bins] of the open call. */
    scratch_bytes = ck_mul_size(2u, ck_mul_size(plane, sizeof(float)));
    if (MEM_SIZE_INVALID(scratch_bytes) || stream_carve(base, &cursor, scratch_bytes, &ptr) != 0) return -1;
    out->stage_mem = ptr;

    /* mic_f, far_f, hop_out [hop] + far_re, far_im [n_bins] + enh_re, enh_im [N * n_bins], one slab;
     * only the slab base is part of the pool ABI. */
    if (!cfg->freq_only) {
        scratch_bytes = ck_add_size(
            ck_mul_size(3u, ck_mul_size(hop, sizeof(float))),
            ck_add_size(ck_mul_size(2u, ck_mul_size(n_bins, sizeof(float))),
                        ck_mul_size(2u, ck_mul_size(plane, sizeof(float)))));
        if (MEM_SIZE_INVALID(scratch_bytes) || stream_carve(base, &cursor, scratch_bytes, &ptr) != 0)
            return -1;
        out->scratch_mem = ptr;
    }

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}

static uint32_t build_hash(const DeepVqeStreamConfig *cfg) {
    uint32_t h = AC_FNV1A_SEED;
    const DeepVqeGrid *g = &cfg->grid;
    h = stream_fnv1a_u32(h, (uint32_t)g->sample_rate);
    h = stream_fnv1a_u32(h, (uint32_t)g->n_fft);
    h = stream_fnv1a_u32(h, (uint32_t)g->hop);
    h = stream_fnv1a_u32(h, (uint32_t)g->n_bins);
    h = stream_fnv1a_u32(h, (uint32_t)g->delay_depth);
    h = stream_fnv1a_u32(h, (uint32_t)g->frames_per_call);
    h = stream_fnv1a_u32(h, (uint32_t)DEEPVQE_STREAM_LAYOUT_VERSION);
    h = stream_fnv1a_u32(h, (uint32_t)DEEPVQE_PREPOST_CARVE_VERSION);
    h = stream_fnv1a_u32(h, (uint32_t)(state_mode(cfg) > 0 ? 1u : 0u));
    h = stream_fnv1a_u32(h, cfg->freq_only ? 1u : 0u);
    return ac_memreq_abi_hash(h);
}

int deepvqe_stream_get_mem_size(const DeepVqeStreamConfig *cfg, StreamPoolDesc *desc) {
    DeepVqeStreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg)) return -1;
    if (deepvqe_stream_layout(cfg, NULL, &layout, &total) != 0) return -1;

    memset(desc, 0, sizeof(*desc));
    desc->descriptor_version = STREAM_POOL_DESC_VERSION;
    desc->layout_version = DEEPVQE_STREAM_LAYOUT_VERSION;
    desc->build_flags_hash = build_hash(cfg);
    desc->alignment = DEEPVQE_STREAM_ALIGNMENT;
    desc->bytes = (uint64_t)total;
    return 0;
}

/* Constructs every carved object; NULL leaves no valid instance. Called after deepvqe_stream_layout() and the caller's
 * descriptor / size / alignment checks. */
static DeepVqeStream *deepvqe_stream_finish_init(const DeepVqeStreamConfig *cfg, const DeepVqeStreamLayout *layout) {
    DeepVqeStream *s = layout->self;
    AcStftConfig scfg;
    DeepVqePrepostConfig pcfg;
    size_t hop, n_bins, plane;
    int i;

    s->grid = cfg->grid;

    if (!cfg->freq_only) {
        s->fft = fft_init(layout->fft_mem, fft_get_mem_size(cfg->grid.n_fft), cfg->grid.n_fft);
        if (!s->fft) return NULL;

        ac_stft_config_default(&scfg, cfg->grid.n_fft);
        scfg.ola = AC_OLA_ACCUMULATE;
        scfg.fft = s->fft;
        if (ac_stft_get_mem_size(&scfg) != layout->stft_bytes || ac_istft_get_mem_size(&scfg) != layout->istft_bytes)
            return NULL;

        s->stft_mic = ac_stft_init(layout->stft_mic_mem, layout->stft_bytes, &scfg);
        if (!s->stft_mic) return NULL;

        s->stft_far = ac_stft_init(layout->stft_far_mem, layout->stft_bytes, &scfg);
        if (!s->stft_far) return NULL;

        s->istft = ac_istft_init(layout->istft_mem, layout->istft_bytes, &scfg);
        if (!s->istft) return NULL;
    }

    if (deepvqe_prepost_config_defaults(&pcfg, &cfg->grid) != 0) return NULL;
    for (i = 0; i < DEEPVQE_STATE_COUNT; ++i) {
        pcfg.state[i] = cfg->state[i];
        pcfg.state_elements[i] = cfg->state_elements[i];
    }
    s->prepost = deepvqe_prepost_init(&pcfg, layout->prepost_mem, layout->prepost_bytes);
    if (!s->prepost) return NULL;

    n_bins = (size_t)cfg->grid.n_bins;
    plane = (size_t)cfg->grid.frames_per_call * n_bins;
    s->mic_re = (float *)layout->stage_mem;
    s->mic_im = s->mic_re + plane;
    if (!cfg->freq_only) {
        hop = (size_t)cfg->grid.hop;
        s->mic_f = (float *)layout->scratch_mem;
        s->far_f = s->mic_f + hop;
        s->hop_out = s->far_f + hop;
        s->far_re = s->hop_out + hop;
        s->far_im = s->far_re + n_bins;
        s->enh_re = s->far_im + n_bins;
        s->enh_im = s->enh_re + plane;
    }

    return s;
}

DeepVqeStream *deepvqe_stream_init(const DeepVqeStreamConfig *cfg, void *pool, size_t pool_bytes,
                                   const StreamPoolDesc *desc) {
    StreamPoolDesc own;
    DeepVqeStreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg)) return NULL;
    if (deepvqe_stream_get_mem_size(cfg, &own) != 0) return NULL;
    if (!stream_pool_desc_equal(desc, &own) || stream_pool_check(pool, pool_bytes, &own) != 0) return NULL;

    memset(pool, 0, (size_t)own.bytes);
    if (deepvqe_stream_layout(cfg, (unsigned char *)pool, &layout, &total) != 0) return NULL;
    if (total != (size_t)own.bytes) return NULL;   /* sizing/carve agreement */

    return deepvqe_stream_finish_init(cfg, &layout);
}

void deepvqe_stream_reset(DeepVqeStream *s) {
    if (!s) return;
    if (s->stft_mic) {   /* a freq_only stream has no framing */
        ac_stft_reset(s->stft_mic);
        ac_stft_reset(s->stft_far);
        ac_istft_reset(s->istft);
    }
    deepvqe_prepost_reset(s->prepost);
    s->open = 0;
    s->pending = 0;
}

unsigned int deepvqe_stream_state_generation(const DeepVqeStream *s) {
    return s ? deepvqe_prepost_state_generation(s->prepost) : 0u;
}

/* Publishes the views after the last pre_frame of the call and opens it. */
static int open_call(DeepVqeStream *s, DeepVqeHopIO *io) {
    if (deepvqe_prepost_views(s->prepost, &io->inputs, &io->outputs) != 0) return STREAM_ERR_CONTRACT;
    io->action = STREAM_WORK_SUBMIT;
    io->state_generation = deepvqe_prepost_state_generation(s->prepost);
    s->open = 1;
    s->pending = 1;
    return 1;
}

/* Closes the open call into re / im (N * n_bins each): commit on a clean run, else N zero frames. A run that left the
 * device state dirty restarts the state (once); a refused validate_run restarted it already; so does a non-finite
 * enhanced bin, which discards the frames computed before it. */
static void close_call(DeepVqeStream *s, int ai_rc, float *re, float *im) {
    DeepVqePrepost *p = s->prepost;
    const int n = s->grid.frames_per_call;
    const size_t nb = (size_t)s->grid.n_bins;
    int ok = 0, k;

    s->open = 0;
    s->pending = 0;
    if (ai_rc == STREAM_RUN_OK) {
        if (deepvqe_prepost_validate_run(p) == DEEPVQE_PREPOST_OK) {
            for (k = 0; k < n; ++k)
                if (deepvqe_prepost_post_frame(p, k, s->mic_re + (size_t)k * nb, s->mic_im + (size_t)k * nb,
                                               re + (size_t)k * nb, im + (size_t)k * nb) != DEEPVQE_PREPOST_OK) break;
            ok = k == n;
            if (!ok) deepvqe_prepost_zero_state(p);
        }
    } else if (ai_rc != STREAM_RUN_NOT_STARTED) {
        deepvqe_prepost_zero_state(p);
    }
    if (!ok) {
        memset(re, 0, (size_t)n * nb * sizeof(float));
        memset(im, 0, (size_t)n * nb * sizeof(float));
    }
}

/* Runs pre_frame on frame k: the mic spectrum sr / si (its slot of the call's staging) and the far spectrum fr / fi. */
static int pre_frame(DeepVqeStream *s, int k, const float *fr, const float *fi) {
    const size_t o = (size_t)k * (size_t)s->grid.n_bins;
    return deepvqe_prepost_pre_frame(s->prepost, k, s->mic_re + o, s->mic_im + o, fr, fi) == DEEPVQE_PREPOST_OK;
}

int deepvqe_stream_pre_process(DeepVqeStream *s, const int16_t *mic_in, const int16_t *far_in, DeepVqeHopIO *io) {
    const int n = s ? s->grid.frames_per_call : 0;
    const size_t hop = s ? (size_t)s->grid.hop : 0u, nb = s ? (size_t)s->grid.n_bins : 0u;
    int k;

    if (!s || !mic_in || !far_in || !io || !s->stft_mic || s->pending) return STREAM_ERR_CONTRACT;
    for (k = 0; k < n; ++k) {
        stream_s16_to_f32(s->mic_f, mic_in + (size_t)k * hop, hop);
        stream_s16_to_f32(s->far_f, far_in + (size_t)k * hop, hop);
        ac_stft_push_planar(s->stft_mic, s->mic_f, s->mic_re + (size_t)k * nb, s->mic_im + (size_t)k * nb);
        ac_stft_push_planar(s->stft_far, s->far_f, s->far_re, s->far_im);
        if (!pre_frame(s, k, s->far_re, s->far_im)) return STREAM_ERR_CONTRACT;
    }
    return open_call(s, io);
}

int deepvqe_stream_pre_process_freq(DeepVqeStream *s, const float *mic_re, const float *mic_im,
                                    const float *far_re, const float *far_im, DeepVqeHopIO *io) {
    size_t plane, nb;
    int k;

    if (!s || !mic_re || !mic_im || !far_re || !far_im || !io || s->pending) return STREAM_ERR_CONTRACT;
    nb = (size_t)s->grid.n_bins;
    plane = (size_t)s->grid.frames_per_call * nb;
    if (!stream_planes_within(mic_re, mic_im, far_re, far_im, plane, BIN_LIMIT_BITS)) return STREAM_ERR_RANGE;
    memcpy(s->mic_re, mic_re, plane * sizeof(float));
    memcpy(s->mic_im, mic_im, plane * sizeof(float));
    for (k = 0; k < s->grid.frames_per_call; ++k)
        if (!pre_frame(s, k, far_re + (size_t)k * nb, far_im + (size_t)k * nb)) return STREAM_ERR_CONTRACT;
    return open_call(s, io);
}

int deepvqe_stream_post_process_freq(DeepVqeStream *s, int ai_rc, float *re, float *im) {
    if (!s || !re || !im || !s->pending) return STREAM_ERR_CONTRACT;
    close_call(s, ai_rc, re, im);
    return 1;
}

int deepvqe_stream_post_process(DeepVqeStream *s, int ai_rc, int16_t *pcm_out) {
    const int n = s ? s->grid.frames_per_call : 0, hop = s ? s->grid.hop : 0;
    const size_t nb = s ? (size_t)s->grid.n_bins : 0u;
    int k;

    if (!s || !pcm_out || !s->istft || !s->pending) return STREAM_ERR_CONTRACT;
    close_call(s, ai_rc, s->enh_re, s->enh_im);   /* all N frames before the first synthesis */
    for (k = 0; k < n; ++k) {
        const int written = ac_istft_push_planar(s->istft, s->enh_re + (size_t)k * nb, s->enh_im + (size_t)k * nb, s->hop_out);

        if (written != hop) {
            /* Defensive only: AC_OLA_ACCUMULATE always returns hop. */
            memset(pcm_out, 0, (size_t)n * (size_t)hop * sizeof(int16_t));
            return STREAM_ERR_CONTRACT;
        }
        sk_clip_scale_to_s16_arr(pcm_out + (size_t)k * (size_t)hop, s->hop_out, hop);
    }
    return 1;
}
