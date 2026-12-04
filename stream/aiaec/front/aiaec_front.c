#include "aiaec_front.h"
#include "aiaec_front_internal.h"

#include <string.h>

#include "aec.h"
#include "aiaec_internal.h"
#include "stream_mem.h"

#define FRONT_MAX_HOP_IN 65536

struct AiaecFront {
    Aec             *aec;
    float           *mic_f;
    float           *far_f;
    float           *formed;
    AiaecAlignEvent *events;
    int              hop;
    int              frames;
    int              hop_in;
};

typedef struct FrontLayout {
    size_t aec_bytes, total;
    void *self, *aec, *mic_f, *far_f, *formed, *events;
} FrontLayout;

/* One carve walk: sizing (base == NULL, the pointers stay NULL) or placing; AIAEC_ERR_POOL on overflow. */
static int front_layout(unsigned char *base, size_t aec_bytes, int hop_in, int hop, FrontLayout *l) {
    size_t cursor = 0;
    const size_t n = (size_t)hop_in;
    if (stream_carve(base, &cursor, sizeof(AiaecFront), &l->self) != 0 ||
        stream_carve(base, &cursor, aec_bytes, &l->aec) != 0 ||
        stream_carve_n(base, &cursor, n, sizeof(float), &l->mic_f) != 0 ||
        stream_carve_n(base, &cursor, n, sizeof(float), &l->far_f) != 0 ||
        stream_carve_n(base, &cursor, n, sizeof(float), &l->formed) != 0 ||
        stream_carve_n(base, &cursor, n / (size_t)hop, sizeof(AiaecAlignEvent), &l->events) != 0)
        return AIAEC_ERR_POOL;
    l->total = ck_align16_size(cursor);
    return MEM_SIZE_INVALID(l->total) ? AIAEC_ERR_POOL : AIAEC_OK;
}

/* The delay policy: BALANCED level, the online matched-filter estimate over 5 filters, the residual state of the AEC. */
static void build_aec_config(const AiaecConfig *cfg, AecConfig *c) {
    aec_config_from_level(c, AEC_LEVEL_BALANCED, cfg->sr);
    c->fft_size = cfg->fft;
    c->delay_mode = AEC_DELAY_MATCHED;
    c->delay_num_filters = 5;
    c->fixed_delay_samples = -1;
    c->residual = AEC_RESIDUAL_STATE;
}

static int validate(const AiaecConfig *cfg, int *hop) {
    AecSignalGrid g;
    if (!cfg) return AIAEC_ERR_NULL;
    /* The front feeds a residual: only the hybrid model takes one. The same codes as aiaec_get_mem_size() for a bad id. */
    if (cfg->model_id != AIAEC_MODEL_ID_HYBRID)
        return cfg->model_id == AIAEC_MODEL_ID_E2E ? AIAEC_ERR_INPUT_KIND : AIAEC_ERR_MODEL_ID;
    if (aec_resolve_signal_grid(cfg->sr, cfg->fft, &g) != AEC_OK || g.is_legacy) return AIAEC_ERR_GRID;
    if (cfg->hop_in <= 0 || cfg->hop_in > FRONT_MAX_HOP_IN || cfg->hop_in % g.hop_size != 0) return AIAEC_ERR_IN_HOP;
    *hop = g.hop_size;
    return AIAEC_OK;
}

static int plan(const AiaecConfig *cfg, int *hop, FrontLayout *l) {
    AecConfig ac;
    int rc = validate(cfg, hop);
    if (rc != AIAEC_OK) return rc;
    build_aec_config(cfg, &ac);
    l->aec_bytes = aec_get_mem_size(&ac);
    if (l->aec_bytes == 0) return AIAEC_FRONT_ERR_AEC;
    return front_layout(NULL, l->aec_bytes, cfg->hop_in, *hop, l);
}

int aiaec_front_get_mem_size(const AiaecConfig *cfg, StreamMemReq *req) {
    FrontLayout l;
    int hop, rc;
    if (!req) return AIAEC_ERR_NULL;
    rc = plan(cfg, &hop, &l);
    if (rc != AIAEC_OK) return rc;
    req->alignment = AIAEC_FRONT_ALIGNMENT;
    req->bytes = (uint64_t)l.total;
    return AIAEC_OK;
}

int aiaec_front_init(const AiaecConfig *cfg, void *pool, size_t pool_bytes, AiaecFront **out) {
    FrontLayout l;
    AecConfig ac;
    AiaecFront *f;
    int hop = 0, rc;

    if (!out) return AIAEC_ERR_NULL;
    *out = NULL;
    rc = plan(cfg, &hop, &l);
    if (rc != AIAEC_OK) return rc;
    if (!pool) return AIAEC_ERR_NULL;
    if (((uintptr_t)pool % AIAEC_FRONT_ALIGNMENT) != 0 || pool_bytes < l.total) return AIAEC_ERR_POOL;
    memset(pool, 0, l.total);
    rc = front_layout((unsigned char *)pool, l.aec_bytes, cfg->hop_in, hop, &l);
    if (rc != AIAEC_OK) return rc;
    f = (AiaecFront *)l.self;
    build_aec_config(cfg, &ac);
    f->aec = aec_init(l.aec, l.aec_bytes, &ac);
    if (!f->aec) return AIAEC_FRONT_ERR_AEC;
    f->mic_f = (float *)l.mic_f;
    f->far_f = (float *)l.far_f;
    f->formed = (float *)l.formed;
    f->events = (AiaecAlignEvent *)l.events;
    f->hop = hop;
    f->hop_in = cfg->hop_in;
    f->frames = cfg->hop_in / hop;
    *out = f;
    return AIAEC_OK;
}

AiaecAlignEvent aiaec_front_event_from_delay_state(int delay_state) {
    AiaecAlignEvent ev;
    ev.changed = (delay_state == (int)AEC_LINEAR_DELAY_CHANGED);
    ev.solid = (delay_state == (int)AEC_LINEAR_DELAY_LOCKED || delay_state == (int)AEC_LINEAR_DELAY_CHANGED);
    return ev;
}

static int run(AiaecFront *f, const float *mic, const float *far, AiaecFrontOut *out) {
    int h;
    for (h = 0; h < f->frames; ++h) {
        AecResidualView rv;
        AecLinearView lv;
        rv.struct_size = sizeof(rv);
        lv.struct_size = sizeof(lv);
        if (aec_process_linear(f->aec, mic + (size_t)h * f->hop, far + (size_t)h * f->hop) != AEC_OK ||
            aec_process_residual(f->aec, NULL) != AEC_OK ||
            aec_get_residual(f->aec, &rv) != AEC_OK || aec_get_linear(f->aec, &lv) != AEC_OK ||
            !rv.formed_hop) {
            aec_reset(f->aec);       /* an earlier hop of this block may already have advanced it */
            return AIAEC_FRONT_ERR_AEC;
        }
        memcpy(f->formed + (size_t)h * f->hop, rv.formed_hop, (size_t)f->hop * sizeof(float));
        f->events[h] = aiaec_front_event_from_delay_state((int)lv.delay_state);
    }
    out->formed_hop = f->formed;
    out->raw_far = far;
    out->events = f->events;
    out->event_count = f->frames;
    out->samples = f->hop_in;
    return AIAEC_OK;
}

int aiaec_front_process_i16(AiaecFront *f, const int16_t *mic, const int16_t *far, int samples, AiaecFrontOut *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!f || !mic || !far || !out) return AIAEC_ERR_NULL;
    if (samples != f->hop_in) return AIAEC_ERR_INPUT_SIZE;
    stream_s16_to_f32(f->mic_f, mic, (size_t)samples);
    stream_s16_to_f32(f->far_f, far, (size_t)samples);
    return run(f, f->mic_f, f->far_f, out);
}

void aiaec_front_fill_align_input(const AiaecFrontOut *out, AiaecInput *in) {
    if (!in) return;
    memset(in, 0, sizeof(*in));
    if (!out) return;
    in->kind = AIAEC_INPUT_RESIDUAL_FAR;
    in->samples = out->samples;
    in->u.residual_far.residual_in = out->formed_hop;
    in->u.residual_far.far_in = out->raw_far;
    in->u.residual_far.events = out->events;
    in->u.residual_far.event_count = out->event_count;
}

int aiaec_front_preprocess(AiaecFront *f, AiaecCtx *ctx, const int16_t *mic, const int16_t *far, StreamWork *work) {
    AiaecFrontOut out;
    AiaecInput in;
    int rc;

    if (work) memset(work, 0, sizeof(*work));
    if (!f || !ctx || !mic || !far || !work) return AIAEC_ERR_NULL;
    rc = aiaec_precheck(ctx, AIAEC_INPUT_RESIDUAL_FAR, f->hop_in, f->frames);
    if (rc != AIAEC_OK) return rc;
    rc = aiaec_front_process_i16(f, mic, far, f->hop_in, &out);
    if (rc != AIAEC_OK) return rc;
    aiaec_front_fill_align_input(&out, &in);
    return aiaec_preprocess(ctx, &in, work);
}

void aiaec_front_reset(AiaecFront *f) {
    if (!f) return;
    aec_reset(f->aec);
    memset(f->formed, 0, (size_t)f->hop_in * sizeof(float));
    memset(f->events, 0, (size_t)f->frames * sizeof(AiaecAlignEvent));
}

const char *aiaec_front_status_text(int code) {
    switch (code) {
    case AIAEC_FRONT_ERR_AEC: return "the AEC library refused the resolved configuration";
    default: return aiaec_status_text(code);
    }
}
