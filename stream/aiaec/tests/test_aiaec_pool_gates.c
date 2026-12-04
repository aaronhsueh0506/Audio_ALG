/* Pool gates of the PCM and _freq families, for one model (-DAIAEC_TEST_MODEL_ID): a pool smaller than get_mem_size() or
 * misaligned is refused (AIAEC_ERR_POOL) with ctx NULL; the exact size and a larger pool construct and write nothing past
 * the size; a bad hop_in propagates its status through every family; the _freq pool size is pinned and the PCM pool is
 * larger by the framing (FFT, two STFT, one ISTFT, PCM scratch). */

#include "aiaec_test_fixture.h"

/* ---- delays, pools, gates ---- */
static void test_bind_and_pool(int fft, int n) {
    const int hop = fft / 2;
    AiaecConfig cfg = make_cfg(fft, n);
    StreamMemReq rb, rf;
    Pair t;
    unsigned char *pool, *raw;
    size_t span;
    int rc;

    {
        AiaecConfig bad_cfg = make_cfg(fft, n);
        AiaecFreqCtx *cf = NULL;
        unsigned char small[64];
        bad_cfg.hop_in += 1;
        CHECK(aiaec_init_freq(&bad_cfg, small, sizeof(small), &cf) == AIAEC_ERR_IN_HOP && cf == NULL &&
              aiaec_get_mem_size_freq(&bad_cfg, &rf) == AIAEC_ERR_IN_HOP,
              "bind: a bad hop_in must propagate AIAEC_ERR_IN_HOP through every family");
    }

    /* both families on pools of exactly their size construct and write nothing outside them */
    if (pair_make(&t, &cfg) != 0) return;
    pair_free(&t);

    /* pools: short and misaligned are refused per family, the exact size and a larger pool construct */
    aiaec_get_mem_size(&cfg, &rb); aiaec_get_mem_size_freq(&cfg, &rf);
    span = (size_t)(rb.bytes > rf.bytes ? rb.bytes : rf.bytes) + 64u;
    pool = stream_test_guarded_pool(span, &raw);
    memset(pool, 0xA5, span);
    {
        AiaecCtx *cb = NULL;
        AiaecFreqCtx *cf = NULL;
        cb = (AiaecCtx *)pool;   /* a refusal must clear it */
        rc = aiaec_init(&cfg, pool, 32u, &cb);
        CHECK(rc == AIAEC_ERR_POOL && cb == NULL, "pool: tiny pool rc=%d", rc);
        cb = (AiaecCtx *)pool;
        rc = aiaec_init(&cfg, pool, (size_t)rb.bytes - 1u, &cb);
        CHECK(rc == AIAEC_ERR_POOL && cb == NULL, "pool: undersized block rc=%d", rc);
        rc = aiaec_init_freq(&cfg, pool, (size_t)rf.bytes - 1u, &cf);
        CHECK(rc == AIAEC_ERR_POOL && cf == NULL, "pool: undersized freq rc=%d", rc);
        cb = (AiaecCtx *)pool;
        rc = aiaec_init(&cfg, pool + 1, (size_t)rb.bytes, &cb);
        CHECK(rc == AIAEC_ERR_POOL && cb == NULL, "pool: misaligned block rc=%d", rc);
        rc = aiaec_init_freq(&cfg, pool + 1, (size_t)rf.bytes, &cf);
        CHECK(rc == AIAEC_ERR_POOL && cf == NULL, "pool: misaligned freq rc=%d", rc);
        CHECK(aiaec_init(&cfg, pool, (size_t)rb.bytes, &cb) == AIAEC_OK && cb != NULL, "pool: the exact block size must construct");
        CHECK(aiaec_init_freq(&cfg, pool, (size_t)rf.bytes + 64u, &cf) == AIAEC_OK && cf != NULL, "pool: a larger freq pool must construct");
        memset(pool, 0x5A, (size_t)rb.bytes + 64u);
        rc = aiaec_init(&cfg, pool, (size_t)rb.bytes + 64u, &cb);
        CHECK(rc == AIAEC_OK && cb != NULL, "pool: a larger block pool must construct, rc=%d", rc);
        {
            size_t t_off;
            int untouched = 1;
            for (t_off = (size_t)rb.bytes; t_off < (size_t)rb.bytes + 64u; ++t_off) if (pool[t_off] != 0x5A) untouched = 0;
            CHECK(untouched, "pool: bytes beyond get_mem_size() were written");
        }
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
        pinned = fft == 1024 ? (n == 2 ? 111360u : 62144u) : fft == 512 ? (n == 4 ? 105408u : 31424u) : 16064u;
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
        pinned = fft == 1024 ? (n == 2 ? 41472u : 20960u) : fft == 512 ? (n == 4 ? 41520u : 10720u) : 5600u;
#endif
        CHECK(rb.bytes - rf.bytes == framing, "pool(fft=%d N=%d): block %llu - _freq %llu is not the framing %zu", fft, n,
                  (unsigned long long)rb.bytes, (unsigned long long)rf.bytes, framing);
        CHECK((size_t)rf.bytes == pinned, "pool(fft=%d N=%d): _freq pool %llu bytes, pinned %zu", fft, n,
              (unsigned long long)rf.bytes, pinned);
    }
    CHECK(stream_test_guards_intact(raw, span), "pool(fft=%d N=%d): an init wrote outside the pool", fft, n);
    printf("test_bind_and_pool(fft=%d N=%d): pool sizes enforced (block/freq %llu/%llu)\n",
           fft, n, (unsigned long long)rb.bytes, (unsigned long long)rf.bytes);
    free(raw);
}

int main(void) {
    test_bind_and_pool(256, 1);
    test_bind_and_pool(512, 1);
    test_bind_and_pool(512, 4);
    test_bind_and_pool(1024, 1);
    test_bind_and_pool(1024, 2);
    return stream_test_summary("test_aiaec_pool_gates", MODEL_E2E ? "deepvqe_s" : "align_ulcnet", NULL);
}
