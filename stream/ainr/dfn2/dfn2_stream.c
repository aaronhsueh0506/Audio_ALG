/* DeepFilterNet2 model stream (dfn2_stream.h). Reads no file: the ERB tables are the caller's. */

#include "dfn2_stream.h"

#include "audio_stft.h"
#include "fft_wrapper.h"
#include "hpf.h"
#include "utility/mem_align.h"
#include "utility/simd_kernels.h"
#include "stream_mem.h"
#include "stream_run.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Largest accepted |bin| of a MODEL-scale spectrum, as IEEE bits: 2^63, so the feature power re^2 + im^2 stays
 * <= 2^127 < FLT_MAX. A larger or non-finite bin would put Inf/NaN into the feature normaliser until reset. */
#define BIN_LIMIT_BITS 0x5F000000u

struct DFN2Stream {
    DFN2Grid grid;

    /* hpf, fft, stft, istft: the PCM half, NULL in a freq_only context (the entries test stft / istft). */
    Hpf        *hpf;     /* NULL unless the config enables the input high-pass */
    FftHandle  *fft;     /* carved once, shared by stft and istft */
    AcStft     *stft;
    AcIstft    *istft;
    DFN2Prepost *prepost;

    /* The application spectra of the call, [N][n_bins] each: the STFT output (PCM) or the caller's app at model scale
     * (freq), read again at post. */
    float *spec_re;
    float *spec_im;
    /* [N][n_bins] each: the model-scale est of a _freq call, and the enhanced frames of a PCM call on their way to the
     * ISTFT. */
    float *work_re;
    float *work_im;

    /* PCM scratch: hop_in, hop_out [hop] each. NULL when freq_only. */
    float *hop_in;
    float *hop_out;

    int open;    /* 0 closed, 1: a job is out, post validates its heads */
    int pending; /* 0 closed, 1: pre succeeded and post is due (every call, independent of `open`: a hop before the
                  * first window opens no frame) */
    int valid_frames;   /* frames of the last post with a spectrum */
    float scale, unscale;   /* dfn2_stft_scale / dfn2_stft_unscale: the _freq entries take and give audio scale */
};

typedef struct DFN2StreamLayout {
    DFN2Stream *self;
    /* hpf_mem .. istft_mem and hop_mem: NULL in a freq_only layout. */
    void       *hpf_mem;      /* NULL region when !cfg->hpf_enable */
    void       *fft_mem;
    void       *stft_mem;
    size_t      stft_bytes;
    void       *istft_mem;
    size_t      istft_bytes;
    void       *prepost_mem;
    size_t      prepost_bytes;
    void       *spec_re_mem;  /* [N][n_bins] each, as work_*_mem */
    void       *spec_im_mem;
    void       *work_re_mem;
    void       *work_im_mem;
    void       *hop_mem;      /* the hop_in/hop_out slab */
} DFN2StreamLayout;

/* Never dereferenced: dfn2_prepost_get_mem_size()'s byte count depends only on cfg->grid and on
 * whether erb_fwd/erb_inv are NULL, never on the pointer values, so sizing does not need the caller's tables. */
static const float SIZING_ERB_DUMMY = 0.0f;

static int cfg_valid(const DFN2StreamConfig *cfg) {
    if (!cfg) return 0;
    if (dfn2_grid_validate(&cfg->grid) != DFN2_GRID_OK) return 0;
    if (!isfinite(cfg->atten_lim_db)) return 0;
    /* hpf_init()'s own accepted range (hpf.h): finite, > 0, < 0.45 * sample_rate. */
    if (cfg->hpf_enable &&
        (!isfinite(cfg->hpf_cutoff_hz) || cfg->hpf_cutoff_hz <= 0.0f ||
         cfg->hpf_cutoff_hz >= 0.45f * (float)cfg->grid.sample_rate))
        return 0;
    /* The HPF runs before the analysis, which a freq_only caller owns. */
    if (cfg->freq_only && cfg->hpf_enable) return 0;
    return 1;
}

/* STFT and ISTFT borrow the stream's one FftHandle (carved once, handed to both as cfg.fft), so each is sized with
 * cfg.fft NULL less the FFT table (stream_borrowed_fft_size()); init asks the borrowed configuration again and refuses
 * a region that is not exactly that. */
static void stft_config(AcStftConfig *scfg, int n_fft, FftHandle *fft) {
    ac_stft_config_default(scfg, n_fft);
    scfg->ola = AC_OLA_ACCUMULATE;
    scfg->spec_scale = dfn2_stft_scale(n_fft);
    scfg->ispec_scale = dfn2_stft_unscale(n_fft);
    scfg->fft = fft;
}

/* One carve walk: sizing (base == NULL, every pointer in *out stays NULL) or carving (base !=
 * NULL, *out holds real addresses into `base`); get_mem_size()/init() agreement is `*total`
 * matching across both calls with the same cfg. -1 on a bad config or an overflowing carve.
 * Carve order (part of DFN2_STREAM_LAYOUT_VERSION/build_flags_hash -- bump both if this changes):
 * self, hpf (if enabled), fft, stft, istft, prepost, spec_re, spec_im, work_re, work_im, hop slab.
 * freq_only: self, prepost, spec_re, spec_im, work_re, work_im. */
static int stream_layout(const DFN2StreamConfig *cfg, unsigned char *base, DFN2StreamLayout *out, size_t *total) {
    size_t cursor = 0;
    void *ptr;
    AcStftConfig scfg;
    DFN2PrepostConfig pcfg;
    size_t pp_bytes, fft_bytes, plane_bytes, hop_bytes;
    size_t hop, n_bins, plane;

    if (!cfg || !out || !total || !cfg_valid(cfg)) return -1;
    memset(out, 0, sizeof(*out));
    hop = (size_t)cfg->grid.hop;
    n_bins = (size_t)cfg->grid.n_bins;
    plane = ck_mul_size((size_t)cfg->grid.frames_per_call, n_bins);

    if (stream_carve(base, &cursor, sizeof(DFN2Stream), &ptr) != 0) return -1;
    out->self = (DFN2Stream *)ptr;

    if (!cfg->freq_only) {
        if (cfg->hpf_enable) {
            size_t hb = hpf_get_mem_size();
            if (hb == 0 || stream_carve(base, &cursor, hb, &ptr) != 0) return -1;
            out->hpf_mem = ptr;
        }

        fft_bytes = fft_get_mem_size(cfg->grid.n_fft);
        if (fft_bytes == 0 || stream_carve(base, &cursor, fft_bytes, &ptr) != 0) return -1;
        out->fft_mem = ptr;

        stft_config(&scfg, cfg->grid.n_fft, NULL);
        out->stft_bytes = stream_borrowed_fft_size(ac_stft_get_mem_size(&scfg), cfg->grid.n_fft);
        out->istft_bytes = stream_borrowed_fft_size(ac_istft_get_mem_size(&scfg), cfg->grid.n_fft);
        if (out->stft_bytes == 0 || out->istft_bytes == 0) return -1;

        if (stream_carve(base, &cursor, out->stft_bytes, &ptr) != 0) return -1;
        out->stft_mem = ptr;
        if (stream_carve(base, &cursor, out->istft_bytes, &ptr) != 0) return -1;
        out->istft_mem = ptr;
    }

    if (dfn2_prepost_config_defaults(&pcfg, &cfg->grid) != DFN2_PREPOST_OK) return -1;
    pcfg.atten_lim_db = cfg->atten_lim_db;
    pcfg.erb_fwd = &SIZING_ERB_DUMMY;
    pcfg.erb_inv = &SIZING_ERB_DUMMY;
    pp_bytes = dfn2_prepost_get_mem_size(&pcfg);
    if (pp_bytes == 0 || stream_carve(base, &cursor, pp_bytes, &ptr) != 0) return -1;
    out->prepost_mem = ptr;
    out->prepost_bytes = pp_bytes;

    plane_bytes = ck_mul_size(plane, sizeof(float));
    if (MEM_SIZE_INVALID(plane_bytes) || stream_carve(base, &cursor, plane_bytes, &ptr) != 0) return -1;
    out->spec_re_mem = ptr;
    if (stream_carve(base, &cursor, plane_bytes, &ptr) != 0) return -1;
    out->spec_im_mem = ptr;
    if (stream_carve(base, &cursor, plane_bytes, &ptr) != 0) return -1;
    out->work_re_mem = ptr;
    if (stream_carve(base, &cursor, plane_bytes, &ptr) != 0) return -1;
    out->work_im_mem = ptr;

    if (!cfg->freq_only) {
        hop_bytes = ck_mul_size(2u, ck_mul_size(hop, sizeof(float)));
        if (MEM_SIZE_INVALID(hop_bytes) || stream_carve(base, &cursor, hop_bytes, &ptr) != 0) return -1;
        out->hop_mem = ptr;
    }

    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}

static uint32_t build_hash(const DFN2StreamConfig *cfg) {
    uint32_t h = AC_FNV1A_SEED;
    const DFN2Grid *g = &cfg->grid;
    const float alphas[] = { g->erb_norm_alpha, g->spec_norm_alpha };
    size_t i;
    h = ac_fnv1a_u32(h, (uint32_t)g->sample_rate);
    h = ac_fnv1a_u32(h, (uint32_t)g->n_fft);
    h = ac_fnv1a_u32(h, (uint32_t)g->hop);
    h = ac_fnv1a_u32(h, (uint32_t)g->n_bins);
    h = ac_fnv1a_u32(h, (uint32_t)g->n_erb);
    h = ac_fnv1a_u32(h, (uint32_t)g->df_bins);
    h = ac_fnv1a_u32(h, (uint32_t)g->df_order);
    h = ac_fnv1a_u32(h, (uint32_t)g->mask_lookahead);
    h = ac_fnv1a_u32(h, (uint32_t)g->df_lookahead);
    h = ac_fnv1a_u32(h, (uint32_t)g->df_history);
    h = ac_fnv1a_u32(h, (uint32_t)g->ring);
    h = ac_fnv1a_u32(h, (uint32_t)g->frames_per_call);
    h = ac_fnv1a_u32(h, (uint32_t)g->input_frames);
    h = ac_fnv1a_u32(h, g->mask_only ? 1u : 0u);
    for (i = 0; i < sizeof alphas / sizeof alphas[0]; ++i) {
        uint32_t bits;
        memcpy(&bits, &alphas[i], sizeof bits);
        h = ac_fnv1a_u32(h, bits);
    }
    h = ac_fnv1a_u32(h, (uint32_t)DFN2_STREAM_LAYOUT_VERSION);
    h = ac_fnv1a_u32(h, (uint32_t)DFN2_PREPOST_CARVE_VERSION);
    h = ac_fnv1a_u32(h, cfg->hpf_enable ? 1u : 0u);
    h = ac_fnv1a_u32(h, cfg->freq_only ? 1u : 0u);
    return ac_memreq_abi_hash(h);
}

int dfn2_stream_get_mem_size(const DFN2StreamConfig *cfg, StreamPoolDesc *desc) {
    DFN2StreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg)) return -1;
    if (stream_layout(cfg, NULL, &layout, &total) != 0) return -1;

    memset(desc, 0, sizeof(*desc));
    desc->descriptor_version = STREAM_POOL_DESC_VERSION;
    desc->layout_version = DFN2_STREAM_LAYOUT_VERSION;
    desc->build_flags_hash = build_hash(cfg);
    desc->alignment = DFN2_STREAM_ALIGNMENT;
    desc->bytes = (uint64_t)total;
    return 0;
}

/* Constructs every carved object over the caller's borrowed ERB tables; NULL leaves nothing that looks like a valid
 * instance. Called after the pool, descriptor and carve agreement passed. */
static DFN2Stream *finish_init(const DFN2StreamConfig *cfg, const DFN2StreamLayout *layout) {
    DFN2Stream *s = layout->self;
    AcStftConfig scfg;
    DFN2PrepostConfig pcfg;

    if (!dfn2_erb_tables_valid(&cfg->grid, cfg->erb_fwd, cfg->erb_inv)) return NULL;

    s->grid = cfg->grid;
    s->scale = dfn2_stft_scale(cfg->grid.n_fft);
    s->unscale = dfn2_stft_unscale(cfg->grid.n_fft);

    if (!cfg->freq_only) {
        if (cfg->hpf_enable) {
            s->hpf = hpf_init(layout->hpf_mem, hpf_get_mem_size(), cfg->hpf_cutoff_hz, cfg->grid.sample_rate);
            if (!s->hpf) return NULL;
        }

        s->fft = fft_init(layout->fft_mem, fft_get_mem_size(cfg->grid.n_fft), cfg->grid.n_fft);
        if (!s->fft) return NULL;

        /* The constructed handle, borrowed by both: each carved region must be exactly the borrowed-handle size. */
        stft_config(&scfg, cfg->grid.n_fft, s->fft);
        if (ac_stft_get_mem_size(&scfg) != layout->stft_bytes || ac_istft_get_mem_size(&scfg) != layout->istft_bytes)
            return NULL;
        s->stft = ac_stft_init(layout->stft_mem, layout->stft_bytes, &scfg);
        if (!s->stft) return NULL;
        s->istft = ac_istft_init(layout->istft_mem, layout->istft_bytes, &scfg);
        if (!s->istft) return NULL;

        s->hop_in = (float *)layout->hop_mem;
        s->hop_out = s->hop_in + cfg->grid.hop;
    }

    if (dfn2_prepost_config_defaults(&pcfg, &cfg->grid) != DFN2_PREPOST_OK) return NULL;
    pcfg.atten_lim_db = cfg->atten_lim_db;
    pcfg.erb_fwd = cfg->erb_fwd;
    pcfg.erb_inv = cfg->erb_inv;
    s->prepost = dfn2_prepost_init(&pcfg, layout->prepost_mem, layout->prepost_bytes);
    if (!s->prepost) return NULL;

    s->spec_re = (float *)layout->spec_re_mem;
    s->spec_im = (float *)layout->spec_im_mem;
    s->work_re = (float *)layout->work_re_mem;
    s->work_im = (float *)layout->work_im_mem;
    return s;
}

DFN2Stream *dfn2_stream_init(const DFN2StreamConfig *cfg, void *pool, size_t pool_bytes, const StreamPoolDesc *desc) {
    StreamPoolDesc own;
    DFN2StreamLayout layout;
    size_t total = 0;

    if (!desc || !cfg_valid(cfg) || !cfg->erb_fwd || !cfg->erb_inv) return NULL;
    if (dfn2_stream_get_mem_size(cfg, &own) != 0) return NULL;
    if (!stream_pool_desc_equal(desc, &own) || stream_pool_check(pool, pool_bytes, &own) != 0) return NULL;

    memset(pool, 0, (size_t)own.bytes);
    if (stream_layout(cfg, (unsigned char *)pool, &layout, &total) != 0) return NULL;
    if (total != (size_t)own.bytes) return NULL;   /* sizing/carve agreement */

    return finish_init(cfg, &layout);
}

void dfn2_stream_reset(DFN2Stream *s) {
    if (!s) return;
    if (s->hpf) hpf_reset(s->hpf);
    if (s->stft) {   /* a freq_only context has no analysis or synthesis */
        ac_stft_reset(s->stft);
        ac_istft_reset(s->istft);
    }
    dfn2_prepost_reset(s->prepost);
    s->open = 0;
    s->pending = 0;
    s->valid_frames = 0;
}

unsigned int dfn2_stream_state_generation(const DFN2Stream *s) {
    return s ? dfn2_prepost_state_generation(s->prepost) : 0u;
}

int dfn2_stream_set_atten_lim(DFN2Stream *s, float atten_lim_db) {
    if (!s || s->pending) return -1;   /* between calls: a hop without a job has no open frame, pending covers it */
    return dfn2_prepost_set_atten_lim(s->prepost, atten_lim_db) != DFN2_PREPOST_OK ? -1 : 0;
}

int dfn2_stream_valid_frames(const DFN2Stream *s) {
    return s ? s->valid_frames : 0;
}

/* The call's N lib pre_frame calls over est (frame-major), then the job's views. The caller has range-checked the
 * freq entries' bins. */
static int open_call(DFN2Stream *s, const float *est_re, const float *est_im, DFN2HopIO *io) {
    const int n = s->grid.frames_per_call;
    const size_t nb = (size_t)s->grid.n_bins;
    int k, ready = DFN2_PREPOST_NOT_READY;

    memset(io, 0, sizeof(*io));
    for (k = 0; k < n; ++k) {
        ready = dfn2_prepost_pre_frame(s->prepost, est_re + (size_t)k * nb, est_im + (size_t)k * nb);
        if (ready == DFN2_PREPOST_ERR_ARG) return STREAM_ERR_CONTRACT;
    }
    if (n > 1 && ready != DFN2_PREPOST_READY) return STREAM_ERR_CONTRACT;
    io->action = STREAM_WORK_BYPASS;
    if (ready == DFN2_PREPOST_READY) {
        if (dfn2_prepost_views(s->prepost, &io->inputs, &io->outputs) != DFN2_PREPOST_OK) return STREAM_ERR_CONTRACT;
        io->action = STREAM_WORK_SUBMIT;
        io->state_generation = dfn2_prepost_state_generation(s->prepost);
        s->open = 1;
    }
    s->pending = 1;
    return 1;
}

/* The accelerator verdict, then the N enhanced frames into re/im ([N][n_bins]): each frame's head when the call
 * committed, else the identity (a refused run has already zeroed the state and advanced the generation once; a BYPASS
 * call has no job and ignores ai_rc). Sets valid_frames. */
static int close_call(DFN2Stream *s, int ai_rc, float *re, float *im) {
    const int n = s->grid.frames_per_call;
    const size_t nb = (size_t)s->grid.n_bins;
    int ok = 0, k, valid = 0;

    s->pending = 0;
    if (s->open) {
        s->open = 0;
        if (ai_rc == STREAM_RUN_OK) {
            ok = dfn2_prepost_validate_run(s->prepost) == DFN2_PREPOST_OK;
        } else if (ai_rc != STREAM_RUN_NOT_STARTED) {
            dfn2_prepost_zero_state(s->prepost);
        }
    }
    s->valid_frames = 0;
    for (k = 0; k < n; ++k) {
        const size_t off = (size_t)k * nb;
        const int r = ok ? dfn2_prepost_post_frame(s->prepost, k, s->spec_re + off, s->spec_im + off, re + off, im + off)
                         : dfn2_prepost_post_frame_identity(s->prepost, s->spec_re + off, s->spec_im + off,
                                                            re + off, im + off);
        if (r == DFN2_PREPOST_ERR_ARG) return STREAM_ERR_CONTRACT;
        valid += r;
    }
    s->valid_frames = valid;
    return 1;
}

int dfn2_stream_pre_process(DFN2Stream *s, const int16_t *pcm_in, DFN2HopIO *io) {
    size_t hop, nb;
    int k;

    if (!s || !pcm_in || !io || !s->stft || s->pending) return STREAM_ERR_CONTRACT;
    hop = (size_t)s->grid.hop;
    nb = (size_t)s->grid.n_bins;
    for (k = 0; k < s->grid.frames_per_call; ++k) {
        stream_s16_to_f32(s->hop_in, pcm_in + (size_t)k * hop, hop);
        if (s->hpf) hpf_process(s->hpf, s->hop_in, s->grid.hop);
        ac_stft_push_planar(s->stft, s->hop_in, s->spec_re + (size_t)k * nb, s->spec_im + (size_t)k * nb);
    }
    return open_call(s, s->spec_re, s->spec_im, io);
}

int dfn2_stream_post_process(DFN2Stream *s, int ai_rc, int16_t *pcm_out) {
    size_t nb;
    int hop, k;

    if (!s || !pcm_out || !s->istft || !s->pending) return STREAM_ERR_CONTRACT;
    hop = s->grid.hop;
    nb = (size_t)s->grid.n_bins;
    /* all N frames before the first synthesis */
    if (close_call(s, ai_rc, s->work_re, s->work_im) != 1) return STREAM_ERR_CONTRACT;
    for (k = 0; k < s->grid.frames_per_call; ++k) {
        ac_istft_push_planar(s->istft, s->work_re + (size_t)k * nb, s->work_im + (size_t)k * nb, s->hop_out);
        sk_clip_scale_to_s16_arr(pcm_out + (size_t)k * (size_t)hop, s->hop_out, hop);
    }
    return 1;
}

int dfn2_stream_pre_process_freq(DFN2Stream *s, const float *est_re, const float *est_im,
                                 const float *app_re, const float *app_im, DFN2HopIO *io) {
    size_t count, k;

    if (!s || !est_re || !est_im || !app_re || !app_im || !io || s->pending) return STREAM_ERR_CONTRACT;
    count = (size_t)s->grid.n_bins * (size_t)s->grid.frames_per_call;
    /* model scale: est in the work planes, app kept for the post, which reads it again */
    for (k = 0; k < count; ++k) {
        s->work_re[k] = est_re[k] * s->scale;
        s->work_im[k] = est_im[k] * s->scale;
        s->spec_re[k] = app_re[k] * s->scale;
        s->spec_im[k] = app_im[k] * s->scale;
    }
    /* a bin that would poison the normaliser until reset: refused before any frame enters */
    if (!stream_planes_within(s->work_re, s->work_im, s->spec_re, s->spec_im, count, BIN_LIMIT_BITS))
        return STREAM_ERR_RANGE;
    return open_call(s, s->work_re, s->work_im, io);
}

int dfn2_stream_post_process_freq(DFN2Stream *s, int ai_rc, float *re, float *im) {
    size_t count, k;

    if (!s || !re || !im || !s->pending) return STREAM_ERR_CONTRACT;
    if (close_call(s, ai_rc, re, im) != 1) return STREAM_ERR_CONTRACT;
    count = (size_t)s->grid.n_bins * (size_t)s->grid.frames_per_call;
    for (k = 0; k < count; ++k) {
        re[k] *= s->unscale;
        im[k] *= s->unscale;
    }
    return 1;
}
