/* Sample-rate bridge between a host's 8/16 kHz grid and a 48 kHz model grid; see ainr_bridge.h for
 * the signal, clock and delay contract. */

#include <limits.h>
#include <stdint.h>
#include <string.h>

#include "ainr_bridge.h"
#include "ainr_bridge_internal.h"
#include "stream_mem.h"
#include "utility/mem_align.h"
#include "audio_resampler.h"
#include "fft_wrapper.h"
#include "audio_stft.h"

#define BRIDGE_ALIGN 16u
#define B48_RATE AINR_BRIDGE_MODEL_RATE
#define B48_FFT  AINR_BRIDGE_MODEL_FFT
#define B48_HOP  (B48_FFT / 2)
#define B48_BINS AINR_BRIDGE_MODEL_BINS
/* Bit pattern of 2^68, the largest |bin| (audio scale) the bridge takes or hands out: the 2^63 bound of a model that
 * scales its spectra by 1/32. A non-finite bin compares above it. */
#define B48_BIN_LIMIT_BITS 0x61800000u
/* FIFO capacities: 511 leftover samples plus one upsampled host hop (<= 768);
 * the output FIFO holds the prefill, one hop of surplus and two downsampled frames. */
#define FIFO48_CAP   1536
#define OUT_FIFO_CAP 1024
/* Hops simulated at init to find the schedule's largest emitted-minus-produced
 * deficit (every supported grid repeats within four hops). */
#define PREFILL_SIM_HOPS 8

struct AinrBridge {
    int fft_n;
    int hop_n;
    int prefill;
    int added_delay_sixths;   /* added delay in sixths of a host sample */
    FftHandle *fft_n_handle;
    FftHandle *fft48;
    AudioResampler *up_e;
    AudioResampler *up_p;
    AudioResampler *down;
    float *win_n;           /* shared by the host-grid synthesis objects */
    float *win48;           /* shared by the 48 kHz analysis and synthesis objects */
    AcIstft *synth_e;       /* host grid, estimate lane */
    AcIstft *synth_p;       /* host grid, apply lane */
    AcIstft *synth48;       /* 48 kHz model output */
    AcStft *stft_e;         /* 48 kHz analysis, estimate lane (owns its history) */
    AcStft *stft_p;         /* 48 kHz analysis, apply lane */
    float *e_hop;
    float *p_hop;
    float *fifo_e;          /* pending 48 kHz samples */
    float *fifo_p;
    float *chunk48;
    float *out_fifo;
    Complex *spec_e48;
    Complex *spec_p48;
    Complex *out48;
    int fill;               /* pending samples in each 48 kHz FIFO */
    int out_fill;
    long long frames48;
    int last_hop_frames;
    int phase;              /* 0 idle, 1 hop begun, 2 model frame open */
};

/* Capability gate: the three host grids the resamplers, FIFO capacities and
 * prefill calibration are sized for; hop = fft / 2. */
static int grid_dims(int sample_rate, int fft_size, int *fft, int *hop) {
    int f = fft_size == 0 ? 256 : fft_size;
    if (sample_rate == 8000) {
        if (f != 256) return -1;
    } else if (sample_rate == 16000) {
        if (f != 256 && f != 512) return -1;
    } else {
        return -1;
    }
    *fft = f;
    *hop = f / 2;
    return 0;
}

/* Everything init needs, derived from the config once. */
typedef struct Resolved {
    int fft_n;
    int hop_n;
    size_t fft_n_bytes;
    size_t fft48_bytes;
    size_t synth_n_bytes;
    size_t synth48_bytes;
    size_t stft48_bytes;
    size_t up_bytes;
    size_t down_bytes;
    size_t bytes;
} Resolved;

/* Bytes of an STFT/ISTFT object that borrows the bridge's FFT handle and window
 * table (the object that carves its own, less those two regions). */
static size_t borrowed_bytes(size_t own_bytes, int fft_size) {
    size_t shared = ck_add_size(ck_align16_size(fft_get_mem_size(fft_size)),
                                ck_align16_size((size_t)fft_size * sizeof(float)));
    return own_bytes > shared ? ck_align16_size(own_bytes - shared) : 0u;
}

/* The pool's regions, in carve order (bump AINR_BRIDGE_LAYOUT_VERSION on a change): the bridge itself, then the FFT
 * handles, resamplers, windows, STFT / ISTFT objects and buffers. */
typedef struct BridgeLayout {
    void *self;
    void *fft_n, *fft48, *up_e, *up_p, *down;
    void *win_n, *win48;
    void *synth_e, *synth_p, *synth48, *stft_e, *stft_p;
    void *e_hop, *p_hop, *fifo_e, *fifo_p, *chunk48, *out_fifo;
    void *spec_e48, *spec_p48, *out48;
} BridgeLayout;

/* One carve walk over r: sizing (base == NULL, the pointers stay NULL) or placing; -1 on overflow. */
static int bridge_layout(const Resolved *r, unsigned char *base, BridgeLayout *l, size_t *total) {
    size_t cursor = 0;
    if (stream_carve(base, &cursor, sizeof(AinrBridge), &l->self) != 0 ||
        stream_carve(base, &cursor, r->fft_n_bytes, &l->fft_n) != 0 ||
        stream_carve(base, &cursor, r->fft48_bytes, &l->fft48) != 0 ||
        stream_carve(base, &cursor, r->up_bytes, &l->up_e) != 0 ||
        stream_carve(base, &cursor, r->up_bytes, &l->up_p) != 0 ||
        stream_carve(base, &cursor, r->down_bytes, &l->down) != 0 ||
        stream_carve_n(base, &cursor, (size_t)r->fft_n, sizeof(float), &l->win_n) != 0 ||
        stream_carve_n(base, &cursor, B48_FFT, sizeof(float), &l->win48) != 0 ||
        stream_carve(base, &cursor, r->synth_n_bytes, &l->synth_e) != 0 ||
        stream_carve(base, &cursor, r->synth_n_bytes, &l->synth_p) != 0 ||
        stream_carve(base, &cursor, r->synth48_bytes, &l->synth48) != 0 ||
        stream_carve(base, &cursor, r->stft48_bytes, &l->stft_e) != 0 ||
        stream_carve(base, &cursor, r->stft48_bytes, &l->stft_p) != 0 ||
        stream_carve_n(base, &cursor, (size_t)r->hop_n, sizeof(float), &l->e_hop) != 0 ||
        stream_carve_n(base, &cursor, (size_t)r->hop_n, sizeof(float), &l->p_hop) != 0 ||
        stream_carve_n(base, &cursor, FIFO48_CAP, sizeof(float), &l->fifo_e) != 0 ||
        stream_carve_n(base, &cursor, FIFO48_CAP, sizeof(float), &l->fifo_p) != 0 ||
        stream_carve_n(base, &cursor, B48_HOP, sizeof(float), &l->chunk48) != 0 ||
        stream_carve_n(base, &cursor, OUT_FIFO_CAP, sizeof(float), &l->out_fifo) != 0 ||
        stream_carve_n(base, &cursor, B48_BINS, sizeof(Complex), &l->spec_e48) != 0 ||
        stream_carve_n(base, &cursor, B48_BINS, sizeof(Complex), &l->spec_p48) != 0 ||
        stream_carve_n(base, &cursor, B48_BINS, sizeof(Complex), &l->out48) != 0)
        return -1;
    *total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(*total) ? -1 : 0;
}

static int resolve(const AinrBridgeConfig *cfg, Resolved *r) {
    BridgeLayout layout;
    if (!cfg || !r || grid_dims(cfg->sample_rate, cfg->fft_size,
                                &r->fft_n, &r->hop_n) != 0)
        return -1;
    if (cfg->lookahead_frames < 0 || cfg->lookahead_frames > AINR_BRIDGE_MAX_LOOKAHEAD) return -1;
    r->fft_n_bytes = fft_get_mem_size(r->fft_n);
    r->fft48_bytes = fft_get_mem_size(B48_FFT);
    {
        AcStftConfig sc;
        ac_stft_config_default(&sc, r->fft_n);
        r->synth_n_bytes = borrowed_bytes(ac_istft_get_mem_size(&sc), r->fft_n);
        ac_stft_config_default(&sc, B48_FFT);
        r->synth48_bytes = borrowed_bytes(ac_istft_get_mem_size(&sc), B48_FFT);
        r->stft48_bytes = borrowed_bytes(ac_stft_get_mem_size(&sc), B48_FFT);
    }
    r->up_bytes = audio_resampler_get_mem_size(cfg->sample_rate, B48_RATE, 1);
    r->down_bytes = audio_resampler_get_mem_size(B48_RATE, cfg->sample_rate, 1);
    if (!r->fft_n_bytes || !r->fft48_bytes || !r->synth_n_bytes ||
        !r->synth48_bytes || !r->stft48_bytes || !r->up_bytes ||
        !r->down_bytes)
        return -1;
    return bridge_layout(r, NULL, &layout, &r->bytes);
}

static void fill_descriptor(const AinrBridgeConfig *cfg, const Resolved *r, StreamPoolDesc *out) {
    uint32_t h = AC_FNV1A_SEED;
    h = ac_fnv1a_u32(h, AINR_BRIDGE_LAYOUT_VERSION);
    h = ac_fnv1a_u32(h, (uint32_t)cfg->sample_rate);
    h = ac_fnv1a_u32(h, (uint32_t)r->fft_n);
    h = ac_fnv1a_u32(h, (uint32_t)cfg->lookahead_frames);
    h = ac_fnv1a_u32(h, (uint32_t)FIFO48_CAP);
    h = ac_fnv1a_u32(h, (uint32_t)OUT_FIFO_CAP);
    /* The resamplers' pool sizes: a pool recorded against another resampler layout
     * is refused on the hash. */
    h = ac_fnv1a_u32(h, (uint32_t)r->up_bytes);
    h = ac_fnv1a_u32(h, (uint32_t)r->down_bytes);
    stream_pool_desc_fill(out, AINR_BRIDGE_LAYOUT_VERSION, ac_memreq_abi_hash(h), BRIDGE_ALIGN, (uint64_t)r->bytes);
}

AinrBridgeConfig ainr_bridge_default_config(int sample_rate, int lookahead_frames) {
    AinrBridgeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sample_rate = sample_rate;
    cfg.fft_size = 0;
    cfg.lookahead_frames = lookahead_frames;
    return cfg;
}

/* The customer's descriptor and the shared StreamPoolDesc are one 32-byte layout; init compares them with the shared gate. */
typedef char ainr_bridge_memreq_is_a_pool_desc[sizeof(AinrBridgeMemReq) == sizeof(StreamPoolDesc) ? 1 : -1];

int ainr_bridge_get_mem_size(const AinrBridgeConfig *cfg, AinrBridgeMemReq *req) {
    Resolved r;
    StreamPoolDesc desc;
    if (!req || resolve(cfg, &r) != 0) return -1;
    fill_descriptor(cfg, &r, &desc);
    memcpy(req, &desc, sizeof *req);
    return 0;
}

static void clear_streams(AinrBridge *b) {
    audio_resampler_reset(b->up_e);
    audio_resampler_reset(b->up_p);
    audio_resampler_reset(b->down);
    ac_istft_reset(b->synth_e);
    ac_istft_reset(b->synth_p);
    ac_istft_reset(b->synth48);
    ac_stft_reset(b->stft_e);
    ac_stft_reset(b->stft_p);
    memset(b->out_fifo, 0, (size_t)OUT_FIFO_CAP * sizeof(float));
    b->fill = 0;
    b->out_fill = b->prefill;
    b->frames48 = 0;
    b->last_hop_frames = 0;
    b->phase = 0;
}

/* Walks the count schedule with the real resamplers on silence to find how many
 * host samples the output FIFO must hold before the first hop. Only counts are
 * used; buffers are cleared again by clear_streams(). Leaves the resamplers reset. */
static int calibrate_prefill(AinrBridge *b) {
    int fill = 0, produced_total = 0, emitted = 0, max_deficit = 0;
    int t, consumed, produced;
    memset(b->e_hop, 0, (size_t)b->hop_n * sizeof(float));
    memset(b->chunk48, 0, (size_t)B48_HOP * sizeof(float));
    audio_resampler_reset(b->up_e);
    audio_resampler_reset(b->down);
    for (t = 0; t < PREFILL_SIM_HOPS; ++t) {
        if (audio_resampler_process(b->up_e, b->e_hop, b->hop_n,
                                    b->fifo_e + fill,
                                    FIFO48_CAP - fill,
                                    &consumed, &produced) != 0 ||
            consumed != b->hop_n)
            return -1;
        fill += produced;
        while (fill >= B48_HOP) {
            fill -= B48_HOP;
            if (audio_resampler_process(b->down, b->chunk48, B48_HOP,
                                        b->out_fifo, OUT_FIFO_CAP,
                                        &consumed, &produced) != 0 ||
                consumed != B48_HOP)
                return -1;
            produced_total += produced;
        }
        emitted += b->hop_n;
        if (emitted - produced_total > max_deficit)
            max_deficit = emitted - produced_total;
    }
    audio_resampler_reset(b->up_e);
    audio_resampler_reset(b->down);
    return max_deficit;
}

static AinrBridge *bridge_construct(const AinrBridgeConfig *cfg, void *mem, size_t bytes, const AinrBridgeMemReq *expected) {
    Resolved r;
    BridgeLayout l;
    StreamPoolDesc given, own;
    AinrBridge *b;
    size_t total = 0;
    int lat_up, lat_down;
    long long sixths;
    if (resolve(cfg, &r) != 0) return NULL;
    fill_descriptor(cfg, &r, &own);
    memcpy(&given, expected, sizeof given);
    if (stream_pool_accept(&given, &own, mem, bytes) != 0) return NULL;
    if (bridge_layout(&r, (unsigned char *)mem, &l, &total) != 0 || total != r.bytes) return NULL;
    b = (AinrBridge *)l.self;
    b->fft_n = r.fft_n;
    b->hop_n = r.hop_n;
    b->fft_n_handle = fft_init(l.fft_n, r.fft_n_bytes, r.fft_n);
    b->fft48 = fft_init(l.fft48, r.fft48_bytes, B48_FFT);
    b->up_e = audio_resampler_init(l.up_e, r.up_bytes, cfg->sample_rate, B48_RATE, 1);
    b->up_p = audio_resampler_init(l.up_p, r.up_bytes, cfg->sample_rate, B48_RATE, 1);
    b->down = audio_resampler_init(l.down, r.down_bytes, B48_RATE, cfg->sample_rate, 1);
    if (!b->fft_n_handle || !b->fft48 || !b->up_e || !b->up_p || !b->down)
        return NULL;
    b->win_n = (float *)l.win_n;
    b->win48 = (float *)l.win48;
    ac_window_build(b->win_n, r.fft_n);
    ac_window_build(b->win48, B48_FFT);
    {
        AcStftConfig nc, wc;
        ac_stft_config_default(&nc, r.fft_n);
        nc.fft = b->fft_n_handle;
        nc.window = b->win_n;
        ac_stft_config_default(&wc, B48_FFT);   /* scales stay 1: a scaled model applies its own */
        wc.fft = b->fft48;
        wc.window = b->win48;
        b->synth_e = ac_istft_init(l.synth_e, r.synth_n_bytes, &nc);
        b->synth_p = ac_istft_init(l.synth_p, r.synth_n_bytes, &nc);
        b->synth48 = ac_istft_init(l.synth48, r.synth48_bytes, &wc);
        b->stft_e = ac_stft_init(l.stft_e, r.stft48_bytes, &wc);
        b->stft_p = ac_stft_init(l.stft_p, r.stft48_bytes, &wc);
    }
    if (!b->synth_e || !b->synth_p || !b->synth48 || !b->stft_e || !b->stft_p)
        return NULL;
    b->e_hop = (float *)l.e_hop;
    b->p_hop = (float *)l.p_hop;
    b->fifo_e = (float *)l.fifo_e;
    b->fifo_p = (float *)l.fifo_p;
    b->chunk48 = (float *)l.chunk48;
    b->out_fifo = (float *)l.out_fifo;
    b->spec_e48 = (Complex *)l.spec_e48;
    b->spec_p48 = (Complex *)l.spec_p48;
    b->out48 = (Complex *)l.out48;

    b->prefill = calibrate_prefill(b);
    lat_up = audio_resampler_latency_input_frames(b->up_e);
    lat_down = audio_resampler_latency_input_frames(b->down);
    if (b->prefill < 0 || b->prefill > OUT_FIFO_CAP / 2 || lat_up < 0 ||
        lat_down < 0)
        return NULL;
    /* Prefill and up latency are whole host samples; the model delay and the down latency are
     * 48 kHz frames, and sample_rate is a multiple of 8000, so frames * sample_rate / 8000
     * is their host-sample value in sixths. */
    sixths = ((long long)b->prefill + lat_up) * AINR_BRIDGE_DELAY_DENOMINATOR +
             ((long long)(cfg->lookahead_frames + 1) * B48_HOP + lat_down) *
                 cfg->sample_rate / 8000;
    if (sixths > INT_MAX) return NULL;
    b->added_delay_sixths = (int)sixths;
    clear_streams(b);
    return b;
}

int ainr_bridge_init(const AinrBridgeConfig *cfg, void *pool, size_t pool_bytes, const AinrBridgeMemReq *req,
                     AinrBridge **out) {
    AinrBridge *b;
    if (!out) return -1;
    *out = NULL;
    if (!req) return -1;
    b = bridge_construct(cfg, pool, pool_bytes, req);
    if (!b) return -1;
    *out = b;
    return 0;
}

void ainr_bridge_reset(AinrBridge *b) {
    if (b) clear_streams(b);
}

int ainr_bridge_reset_synthesis(AinrBridge *b) {
    if (!b || b->phase != 0) return -1;
    ac_istft_reset(b->synth_e);
    ac_istft_reset(b->synth_p);
    return 0;
}

/* Upsamples one host hop into the FIFO's pending region; returns the count
 * produced, or -1. */
static int push_up(AinrBridge *b, AudioResampler *up, const float *hop, float *fifo) {
    int consumed, produced;
    if (audio_resampler_process(up, hop, b->hop_n, fifo + b->fill,
                                FIFO48_CAP - b->fill, &consumed,
                                &produced) != 0 ||
        consumed != b->hop_n)
        return -1;
    return produced;
}

int ainr_bridge_begin(AinrBridge *b, const Complex *estimate_spec, const Complex *apply_spec) {
    int produced_e, produced_p;
    size_t parts;
    if (!b || !estimate_spec || !apply_spec || b->phase != 0) return -1;
    parts = 2 * (size_t)(b->fft_n / 2 + 1);   /* a bin is finite and at most 2^68 in both its parts */
    if (!stream_plane_within((const float *)estimate_spec, parts, B48_BIN_LIMIT_BITS) ||
        !stream_plane_within((const float *)apply_spec, parts, B48_BIN_LIMIT_BITS))
        return -1;
    ac_istft_push(b->synth_e, estimate_spec, b->e_hop);
    ac_istft_push(b->synth_p, apply_spec, b->p_hop);
    produced_e = push_up(b, b->up_e, b->e_hop, b->fifo_e);
    produced_p = push_up(b, b->up_p, b->p_hop, b->fifo_p);
    if (produced_e < 0 || produced_p != produced_e) return -1;
    b->fill += produced_e;
    b->last_hop_frames = 0;
    b->phase = 1;
    return 0;
}

int ainr_bridge_model_begin(AinrBridge *b, AinrBridgeFrame *frame) {
    if (!b || !frame || b->phase != 1) return -1;
    while (b->fill >= B48_HOP) {
        /* 48 kHz sqrt-Hann 1024/512 analysis; each STFT object keeps its lane's history. */
        ac_stft_push(b->stft_e, b->fifo_e, b->spec_e48);
        ac_stft_push(b->stft_p, b->fifo_p, b->spec_p48);
        b->fill -= B48_HOP;
        memmove(b->fifo_e, b->fifo_e + B48_HOP, (size_t)b->fill * sizeof(float));
        memmove(b->fifo_p, b->fifo_p + B48_HOP, (size_t)b->fill * sizeof(float));
        memset(b->out48, 0, (size_t)B48_BINS * sizeof(Complex));
        b->phase = 2;
        if (stream_plane_within((const float *)b->spec_e48, 2 * (size_t)B48_BINS, B48_BIN_LIMIT_BITS) &&
            stream_plane_within((const float *)b->spec_p48, 2 * (size_t)B48_BINS, B48_BIN_LIMIT_BITS)) {
            frame->estimate_spec = b->spec_e48;
            frame->apply_spec = b->spec_p48;
            frame->out_spec = b->out48;
            return 1;
        }
        if (ainr_bridge_model_end(b) != 0) return -1;   /* out_spec is zero: the model never sees this frame */
    }
    return 0;
}

/* The frame's out_spec -> 48 kHz WOLA -> resample down into the host FIFO. */
int ainr_bridge_model_end(AinrBridge *b) {
    int consumed, produced;
    if (!b || b->phase != 2) return -1;
    b->phase = 1;
    ac_istft_push(b->synth48, b->out48, b->chunk48);
    if (audio_resampler_process(b->down, b->chunk48, B48_HOP,
                                b->out_fifo + b->out_fill,
                                OUT_FIFO_CAP - b->out_fill,
                                &consumed, &produced) != 0 ||
        consumed != B48_HOP)
        return -1;
    b->out_fill += produced;
    ++b->frames48;
    ++b->last_hop_frames;
    return 0;
}

int ainr_bridge_finish(AinrBridge *b, float *out_hop) {
    if (!b || !out_hop || b->phase != 1 || b->fill >= B48_HOP) return -1;
    if (b->out_fill < b->hop_n) return -1;   /* excluded by the prefill */
    b->phase = 0;
    memcpy(out_hop, b->out_fifo, (size_t)b->hop_n * sizeof(float));
    b->out_fill -= b->hop_n;
    memmove(b->out_fifo, b->out_fifo + b->hop_n,
            (size_t)b->out_fill * sizeof(float));
    return 0;
}

int ainr_bridge_hop_size(const AinrBridge *b) {
    return b ? b->hop_n : -1;
}

int ainr_bridge_n_freqs(const AinrBridge *b) {
    return b ? b->fft_n / 2 + 1 : -1;
}

int ainr_bridge_added_delay_samples(const AinrBridge *b) {
    return b ? b->added_delay_sixths / AINR_BRIDGE_DELAY_DENOMINATOR : -1;
}

int ainr_bridge_added_delay_exact(const AinrBridge *b, int *numerator, int *denominator) {
    if (!b || !numerator || !denominator) return -1;
    *numerator = b->added_delay_sixths;
    *denominator = AINR_BRIDGE_DELAY_DENOMINATOR;
    return 0;
}

void ainr_bridge_get_counters(const AinrBridge *b, long long *frames_48k, int *last_hop_frames) {
    if (frames_48k) *frames_48k = b ? b->frames48 : 0;
    if (last_hop_frames) *last_hop_frames = b ? b->last_hop_frames : 0;
}

int ainr_bridge_get_host_hops(const AinrBridge *b, const float **estimate_hop,
                              const float **apply_hop) {
    if (!b) return -1;
    if (estimate_hop) *estimate_hop = b->e_hop;
    if (apply_hop) *apply_hop = b->p_hop;
    return 0;
}
