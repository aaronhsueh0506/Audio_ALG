/* Event mapping, configuration gates, pool gates and input gates of aiaec_front, without needing the
 * AEC to converge. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aec.h"
#include "aiaec_front_internal.h"
#include "stream_test.h"

static AiaecConfig cfg_of(int sr, int fft, int hop_in) {
    AiaecConfig g;
    g.sr = sr; g.fft = fft; g.hop_in = hop_in; g.model_id = AIAEC_MODEL_ID_HYBRID;
    return g;
}

static int init_err(const AiaecConfig *fc) {
    StreamMemReq req;
    void *pool = NULL;
    AiaecFront *f = NULL;
    int err = aiaec_front_get_mem_size(fc, &req);
    if (err != AIAEC_OK) {
        /* the size query refuses; init must name the same reason */
        char scratch[64] __attribute__((aligned(16)));
        CHECK(aiaec_front_init(fc, scratch, sizeof(scratch), &f) == err && f == NULL, "init accepted a config the size query refused");
        return err;
    }
    if (posix_memalign(&pool, 16, (size_t)req.bytes) != 0) abort();
    err = aiaec_front_init(fc, pool, (size_t)req.bytes, &f);
    free(pool);
    return err;
}

static void test_event_mapping(void) {
    AiaecAlignEvent e;
    e = aiaec_front_event_from_delay_state(AEC_LINEAR_DELAY_UNLOCKED);
    CHECK(e.changed == 0 && e.solid == 0, "UNLOCKED -> %d/%d", e.changed, e.solid);
    e = aiaec_front_event_from_delay_state(AEC_LINEAR_DELAY_LOCKED);
    CHECK(e.changed == 0 && e.solid == 1, "LOCKED -> changed=%d solid=%d", e.changed, e.solid);
    e = aiaec_front_event_from_delay_state(AEC_LINEAR_DELAY_CHANGED);
    CHECK(e.changed == 1 && e.solid == 1, "CHANGED -> changed=%d solid=%d", e.changed, e.solid);
    e = aiaec_front_event_from_delay_state(-1);
    CHECK(e.changed == 0 && e.solid == 0, "-1 -> %d/%d", e.changed, e.solid);
    e = aiaec_front_event_from_delay_state(3);
    CHECK(e.changed == 0 && e.solid == 0, "3 -> %d/%d", e.changed, e.solid);
}

static void test_config_gates(void) {
    AiaecConfig fc;
    StreamMemReq req;

    fc = cfg_of(16000, 256, 128);
    CHECK(aiaec_front_get_mem_size(&fc, &req) == AIAEC_OK && req.bytes > 0, "16k/256/128 refused");
    CHECK(init_err(&fc) == AIAEC_OK, "16k/256/128 init");
    fc = cfg_of(16000, 256, 1024);
    CHECK(init_err(&fc) == AIAEC_OK, "16k/256/1024 init");
    fc = cfg_of(16000, 512, 256);
    CHECK(init_err(&fc) == AIAEC_OK, "16k/512/256 init");
    fc = cfg_of(48000, 1024, 512);
    CHECK(init_err(&fc) == AIAEC_OK, "48k/1024/512 init");

    fc = cfg_of(16000, 256, 129);   CHECK(init_err(&fc) == AIAEC_ERR_IN_HOP, "hop_in 129");
    fc = cfg_of(16000, 256, 0);     CHECK(init_err(&fc) == AIAEC_ERR_IN_HOP, "hop_in 0");
    fc = cfg_of(16000, 256, -128);  CHECK(init_err(&fc) == AIAEC_ERR_IN_HOP, "hop_in -128");
    fc = cfg_of(16000, 256, 128 * 1024); CHECK(init_err(&fc) == AIAEC_ERR_IN_HOP, "hop_in too large");
    fc = cfg_of(44100, 256, 128);   CHECK(init_err(&fc) == AIAEC_ERR_GRID, "44.1k");
    fc = cfg_of(16000, 1024, 512);  CHECK(init_err(&fc) == AIAEC_ERR_GRID, "16k/1024");
    fc = cfg_of(8000, 256, 128);    CHECK(init_err(&fc) == AIAEC_ERR_GRID, "8k legacy grid");
    CHECK(aiaec_front_get_mem_size(NULL, &req) == AIAEC_ERR_NULL, "NULL grid size");
    {
        AiaecFront *f = NULL;
        int err = aiaec_front_init(NULL, NULL, 0, &f);
        CHECK(f == NULL && err == AIAEC_ERR_NULL, "NULL grid init err=%d", err);
    }
}

static void test_pool_and_input_gates(void) {
    AiaecConfig fc = cfg_of(16000, 256, 256);
    StreamMemReq req;
    size_t bytes;
    const size_t guard = 64;
    unsigned char *raw = NULL;
    unsigned char *pool;
    AiaecFront *f;
    AiaecFrontOut out;
    int16_t mic[256], far[256];
    int err = 0, i;

    if (aiaec_front_get_mem_size(&fc, &req) != AIAEC_OK) abort();
    bytes = (size_t)req.bytes;
    if (posix_memalign((void **)&raw, 16, bytes + 2 * guard) != 0) abort();
    pool = raw + guard;
    memset(raw, 0xA5, bytes + 2 * guard);

    err = aiaec_front_init(&fc, pool, bytes - 16, &f);
    CHECK(f == NULL && err == AIAEC_ERR_POOL, "undersized pool err=%d", err);
    err = aiaec_front_init(&fc, pool + 1, bytes, &f);
    CHECK(f == NULL && err == AIAEC_ERR_POOL, "misaligned pool err=%d", err);
    err = aiaec_front_init(&fc, NULL, bytes, &f);
    CHECK(f == NULL && err == AIAEC_ERR_NULL, "NULL pool err=%d", err);

    err = aiaec_front_init(&fc, pool, bytes, &f);
    CHECK(f != NULL && err == AIAEC_OK, "exact pool err=%d", err);
    if (!f) { free(raw); return; }

    for (i = 0; i < 256; ++i) { mic[i] = (int16_t)(i * 7); far[i] = (int16_t)(-i * 5); }
    CHECK(aiaec_front_process_i16(f, mic, far, 128, &out) == AIAEC_ERR_INPUT_SIZE, "short block");
    CHECK(out.formed_hop == NULL && out.events == NULL && out.event_count == 0, "out not cleared on a refusal");
    CHECK(aiaec_front_process_i16(f, mic, far, 512, &out) == AIAEC_ERR_INPUT_SIZE, "long block");
    CHECK(aiaec_front_process_i16(NULL, mic, far, 256, &out) == AIAEC_ERR_NULL, "NULL front");
    CHECK(aiaec_front_process_i16(f, NULL, far, 256, &out) == AIAEC_ERR_NULL, "NULL mic");
    CHECK(aiaec_front_process_i16(f, mic, NULL, 256, &out) == AIAEC_ERR_NULL, "NULL far");
    CHECK(aiaec_front_process_i16(f, mic, far, 256, NULL) == AIAEC_ERR_NULL, "NULL out");

    CHECK(aiaec_front_process_i16(f, mic, far, 256, &out) == AIAEC_OK, "i16 block");
    CHECK(out.event_count == 2 && out.samples == 256 && out.formed_hop && out.raw_far && out.events, "out shape");
    CHECK(out.raw_far[3] == (float)far[3] / 32768.0f, "raw_far scale");
    aiaec_front_reset(f);
    aiaec_front_reset(NULL);

    {
        AiaecInput in;
        aiaec_front_fill_align_input(&out, &in);
        CHECK(in.kind == AIAEC_INPUT_RESIDUAL_FAR && in.samples == 256 &&
              in.u.residual_far.residual_in == out.formed_hop && in.u.residual_far.far_in == out.raw_far &&
              in.u.residual_far.events == out.events && in.u.residual_far.event_count == 2, "fill_align_input");
    }

    for (i = 0; i < (int)guard; ++i)
        CHECK(raw[i] == 0xA5 && raw[guard + bytes + (size_t)i] == 0xA5, "pool guard byte %d overwritten", i);
    free(raw);
}

/* The matched-filter policy is five filters: AEC_DELAY_NUM_FILTERS_MAX is what the front documents. */
static void test_aec_constants_pin(void) {
    CHECK(AEC_DELAY_NUM_FILTERS_MAX == 5,
          "AEC_DELAY_NUM_FILTERS_MAX is %d, aiaec_front documents 5 matched filters",
          (int)AEC_DELAY_NUM_FILTERS_MAX);
}

int main(void) {
    test_aec_constants_pin();
    test_event_mapping();
    test_config_gates();
    test_pool_and_input_gates();
    return stream_test_summary("test_front_events", NULL, NULL);
}
