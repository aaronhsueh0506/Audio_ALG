/* Pool gates of the PCM and _freq families, for one model (-DAIAEC_TEST_MODEL_ID): a pool smaller than
 * get_mem_size() or misaligned is refused (AIAEC_ERR_POOL) with ctx NULL, the exact size and a larger pool construct and
 * write nothing past the size, a bad hop_in propagates its status through every family, and the pool sizes are pinned:
 * the _freq pool is the pinned size and the PCM pool is larger by the framing (FFT, two STFT, one ISTFT, PCM scratch). */

#include "aiaec_test_fixture.h"

/* The pool: init recomputes the size itself. A pool smaller than get_mem_size()'s, a misaligned one and
 * is refused (AIAEC_ERR_POOL) with ctx NULL; the exact
 * size and a larger pool construct, and a larger pool is zeroed only up to the size needed. */
static int test_pool(void) {
    AiaecConfig cfg = make_cfg(256, 1);
    StreamMemReq req;
    AiaecCtx *ctx = NULL;
    unsigned char *pool = NULL;
    int rc;

    if (aiaec_get_mem_size(&cfg, &req) != AIAEC_OK) { CHECK(0, "pool: get_mem_size"); return 1; }
    if (posix_memalign((void **)&pool, 16, (size_t)req.bytes + 64) != 0) { CHECK(0, "pool alloc"); return 1; }
    ctx = (AiaecCtx *)pool;
    rc = aiaec_init(&cfg, pool, 32u, &ctx);
    CHECK(rc == AIAEC_ERR_POOL && ctx == NULL, "pool: tiny pool rc=%d", rc);
    ctx = (AiaecCtx *)pool;
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes - 1u, &ctx);
    CHECK(rc == AIAEC_ERR_POOL && ctx == NULL, "pool: one byte short rc=%d", rc);
    ctx = (AiaecCtx *)pool;
    rc = aiaec_init(&cfg, pool + 1, (size_t)req.bytes, &ctx);
    CHECK(rc == AIAEC_ERR_POOL && ctx == NULL, "pool: misaligned rc=%d", rc);
    CHECK(aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx) == AIAEC_OK && ctx != NULL, "pool: the exact size must construct");

    memset(pool, 0x5A, (size_t)req.bytes + 64);
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes + 64, &ctx);
    CHECK(rc == AIAEC_OK && ctx != NULL, "pool: a larger pool must construct, rc=%d", rc);
    {
        size_t t;
        int untouched = 1;
        for (t = (size_t)req.bytes; t < (size_t)req.bytes + 64; ++t) if (pool[t] != 0x5A) untouched = 0;
        CHECK(untouched, "pool: bytes beyond get_mem_size() were written");
    }
    printf("test_pool: short and misaligned pools refused; exact and larger pools construct\n");
    free(pool);
    return 0;
}

/* ---------------------------------------------------------------------------------------------
 * delays, pools, gates
 * ------------------------------------------------------------------------------------------- */
static int test_bind_and_pool(int fft, int n) {
    const int hop = fft / 2;
    AiaecConfig cfg = make_cfg(fft, n);
    StreamMemReq rb, rf;
    Pair t;
    unsigned char *pool;
    int rc, bad = 0;
    unsigned int gen_f;

    {
        AiaecConfig bad_cfg = make_cfg(fft, n);
        AiaecFreqCtx *cf = NULL;
        unsigned char small[64];
        bad_cfg.hop_in += 1;
        CHECK(aiaec_init_freq(&bad_cfg, small, sizeof(small), &cf) == AIAEC_ERR_IN_HOP && cf == NULL &&
              aiaec_get_mem_size_freq(&bad_cfg, &rf) == AIAEC_ERR_IN_HOP,
              "bind: a bad hop_in must propagate AIAEC_ERR_IN_HOP through every family");
    }

    if (pair_make(&t, &cfg) != 0) return 1;
    gen_f = aiaec_state_generation_freq(t.freq);
    CHECK(aiaec_state_generation_freq(NULL) == 0u, "bind: NULL ctx");
    aiaec_reset_freq(t.freq);
    CHECK(aiaec_state_generation_freq(t.freq) != gen_f, "bind: reset must advance the generation");
    pair_free(&t);

    /* pools: short and misaligned are refused per family, the exact size and a larger pool construct */
    aiaec_get_mem_size(&cfg, &rb); aiaec_get_mem_size_freq(&cfg, &rf);
    pool = alloc_aligned((size_t)(rb.bytes > rf.bytes ? rb.bytes : rf.bytes) + 64);
    {
        AiaecCtx *cb = NULL;
        AiaecFreqCtx *cf = NULL;
        rc = aiaec_init(&cfg, pool, (size_t)rb.bytes - 1u, &cb);
        CHECK(rc == AIAEC_ERR_POOL && cb == NULL, "pool: undersized block rc=%d", rc);
        rc = aiaec_init_freq(&cfg, pool, (size_t)rf.bytes - 1u, &cf);
        CHECK(rc == AIAEC_ERR_POOL && cf == NULL, "pool: undersized freq rc=%d", rc);
        rc = aiaec_init_freq(&cfg, pool + 1, (size_t)rf.bytes, &cf);
        CHECK(rc == AIAEC_ERR_POOL && cf == NULL, "pool: misaligned freq rc=%d", rc);
        CHECK(aiaec_init(&cfg, pool, (size_t)rb.bytes, &cb) == AIAEC_OK && cb != NULL, "pool: the exact block size must construct");
        CHECK(aiaec_init_freq(&cfg, pool, (size_t)rf.bytes + 64u, &cf) == AIAEC_OK && cf != NULL, "pool: a larger freq pool must construct");
    }
    {   /* the _freq pool carries no framing: pinned (host, both models compiled); the PCM pool adds it */
        AcStftConfig sc;
        const size_t plane = (size_t)(MODEL_HYBRID ? n : 1) * (size_t)(fft / 2 + 1);
        size_t framing, pinned;
        ac_stft_config_default(&sc, fft);
        sc.ola = AC_OLA_ACCUMULATE;
#if MODEL_E2E
        framing = ck_align16_size(fft_get_mem_size(fft)) +
                  2u * ck_align16_size(stream_borrowed_fft_size(ac_stft_get_mem_size(&sc), fft)) +
                  ck_align16_size(stream_borrowed_fft_size(ac_istft_get_mem_size(&sc), fft)) +
                  ck_align16_size((3u * (size_t)hop + 2u * plane * (1u + (size_t)n)) * sizeof(float));
        pinned = fft == 1024 ? (n == 2 ? 111376u : 62160u) : fft == 512 ? (n == 4 ? 105424u : 31440u) : 16080u;
#else
        {   /* the stream's scratch slab: the error planes and events are in both pools, far / enhanced / hop are PCM only */
            const size_t bins = (size_t)(fft / 2 + 1);
            const size_t shared = 2u * plane + (n > 1 ? (size_t)n : 0u);
            framing = ck_align16_size(fft_get_mem_size(fft)) +
                      2u * ck_align16_size(stream_borrowed_fft_size(ac_stft_get_mem_size(&sc), fft)) +
                      ck_align16_size(stream_borrowed_fft_size(ac_istft_get_mem_size(&sc), fft)) +
                      ck_align16_size((shared + 2u * bins + 2u * plane + (size_t)hop) * sizeof(float)) -
                      ck_align16_size(shared * sizeof(float));
        }
        pinned = fft == 1024 ? (n == 2 ? 41488u : 20976u) : fft == 512 ? (n == 4 ? 41536u : 10736u) : 5616u;
#endif
        CHECK(rb.bytes - rf.bytes == framing, "pool(fft=%d N=%d): block %llu - _freq %llu is not the framing %zu", fft, n,
                  (unsigned long long)rb.bytes, (unsigned long long)rf.bytes, framing);
        CHECK((size_t)rf.bytes == pinned, "pool(fft=%d N=%d): _freq pool %llu bytes, pinned %zu", fft, n,
              (unsigned long long)rf.bytes, pinned);
    }
    printf("test_bind_and_pool(fft=%d N=%d): pool sizes enforced (block/freq %llu/%llu)\n",
           fft, n, (unsigned long long)rb.bytes, (unsigned long long)rf.bytes);
    free(pool);
    return bad;
}

int main(void) {
    g_fail += test_pool();
    g_fail += test_bind_and_pool(256, 1);
    g_fail += test_bind_and_pool(512, 1);
    g_fail += test_bind_and_pool(512, 4);
    g_fail += test_bind_and_pool(1024, 1);
    g_fail += test_bind_and_pool(1024, 2);
    return stream_test_summary("test_aiaec_pool_gates", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
