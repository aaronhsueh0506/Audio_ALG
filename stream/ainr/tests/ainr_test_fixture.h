/* Host test fixture of the ainr suites: in-memory ERB tables, the aligned pool allocator and the dispatch over the two entry
 * families. Header-only; not part of the library. */

#ifndef AINR_TEST_FIXTURE_H
#define AINR_TEST_FIXTURE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../ainr.h"
#include "../dfn2/tests/erb_fixture.h"   /* erb_fixture_pattern(), erb_fixture_unit_inv() */
#include "stream_test.h"

/* The model the test configs carry: the full model unless the build passes -DAINR_TEST_MODEL_ID. */
#ifndef AINR_TEST_MODEL_ID
#define AINR_TEST_MODEL_ID AINR_MODEL_ID_FULL
#endif

/* The summary tag of a per-model run. */
#if AINR_TEST_MODEL_ID == AINR_MODEL_ID_LITE
#define AINR_TEST_MODEL_TAG "lite"
#elif AINR_TEST_MODEL_ID == AINR_MODEL_ID_FULL_L0
#define AINR_TEST_MODEL_TAG "full_l0"
#else
#define AINR_TEST_MODEL_TAG "full"
#endif

/* ERB_PATTERN: fwd[i] = (i % 17) * 0.01, inverse splitting bin k 0.75 / 0.25 over bands k % n_erb and (k + 1) % n_erb.
 * ERB_IDENTITY: every bin in one contiguous band, forward = band mean, inverse = 1 (a unit mask is a unit gain).
 * ERB_NOT_PARTITION: inv at bin-major index i = ((i + 3) % 11) * 0.02, bins not summing to 1 (refused by init).
 * ERB_BAND0: zero forward table, band 0 owns every bin. */
typedef enum AinrFixtureErb { ERB_PATTERN = 0, ERB_IDENTITY = 1, ERB_NOT_PARTITION = 2, ERB_BAND0 = 3 } AinrFixtureErb;

/* In-memory ERB tables as AinrConfig takes them: fwd bin-major [n_bins][n_erb], inv band-major [n_erb][n_bins]; n_erb is
 * the AinrConfig.n_bands value (a test may overwrite it). */
typedef struct ErbTables { float *fwd, *inv; int n_erb; } ErbTables;

static inline ErbTables erb_tables(int n_bins, int n_erb, AinrFixtureErb mode)
{
    size_t elems = (size_t)n_bins * (size_t)n_erb, i;
    int k, e;
    ErbTables t;

    t.n_erb = n_erb;
    t.fwd = (float *)calloc(elems, sizeof(float));
    t.inv = (float *)calloc(elems, sizeof(float));
    if (!t.fwd || !t.inv) { fprintf(stderr, "calloc fail\n"); exit(1); }
    if (mode == ERB_IDENTITY) {
        int *size = (int *)calloc((size_t)n_erb, sizeof(int));
        if (!size) { fprintf(stderr, "calloc fail\n"); exit(1); }
        for (k = 0; k < n_bins; ++k) size[(int)((long long)k * n_erb / n_bins)]++;
        for (k = 0; k < n_bins; ++k) {
            e = (int)((long long)k * n_erb / n_bins);
            t.fwd[(size_t)k * (size_t)n_erb + (size_t)e] = 1.0f / (float)size[e];
            t.inv[(size_t)e * (size_t)n_bins + (size_t)k] = 1.0f;
        }
        free(size);
    } else if (mode == ERB_BAND0) {
        erb_fixture_unit_inv(t.inv, n_bins, n_erb);
    } else if (mode == ERB_NOT_PARTITION) {
        for (k = 0; k < n_bins; ++k)
            for (e = 0; e < n_erb; ++e) {
                i = (size_t)k * (size_t)n_erb + (size_t)e;
                t.fwd[i] = (float)(i % 17) * 0.01f;
                t.inv[(size_t)e * (size_t)n_bins + (size_t)k] = (float)((i + 3) % 11) * 0.02f;
            }
    } else {
        erb_fixture_pattern(t.fwd, t.inv, n_bins, n_erb);
    }
    return t;
}

static inline ErbTables erb_tables_synthetic(int n_bins, int n_erb) { return erb_tables(n_bins, n_erb, ERB_PATTERN); }
static inline ErbTables erb_tables_identity(int n_bins, int n_erb) { return erb_tables(n_bins, n_erb, ERB_IDENTITY); }
static inline ErbTables erb_tables_non_partition(int n_bins, int n_erb) { return erb_tables(n_bins, n_erb, ERB_NOT_PARTITION); }

static inline void erb_tables_free(ErbTables *t)
{
    free(t->fwd); free(t->inv);
    t->fwd = NULL; t->inv = NULL; t->n_erb = 0;
}

/* cfg with t's tables and band count set (cfg is not modified). */
static inline AinrConfig ainr_cfg_with(const AinrConfig *cfg, const ErbTables *t)
{
    AinrConfig c = *cfg;
    c.fb_fwd = t ? t->fwd : NULL;
    c.fb_inv = t ? t->inv : NULL;
    c.n_bands = t ? t->n_erb : cfg->n_bands;
    return c;
}

static inline int ainr_init_t(const AinrConfig *cfg, const ErbTables *t, void *pool, size_t bytes, AinrCtx **ctx)
{
    AinrConfig c;
    if (!cfg) return ainr_init(NULL, pool, bytes, ctx);
    c = ainr_cfg_with(cfg, t);
    return ainr_init(&c, pool, bytes, ctx);
}

static inline int ainr_init_freq_t(const AinrConfig *cfg, const ErbTables *t, void *pool, size_t bytes,
                                   AinrFreqCtx **ctx)
{
    AinrConfig c;
    if (!cfg) return ainr_init_freq(NULL, pool, bytes, ctx);
    c = ainr_cfg_with(cfg, t);
    return ainr_init_freq(&c, pool, bytes, ctx);
}

/* A deterministic non-silent hop of int16 samples; `seed` moves the pattern. */
static inline void fill_pcm(int16_t *pcm, int n, int seed)
{
    int i;
    for (i = 0; i < n; ++i) pcm[i] = (int16_t)((i * 13 + seed * 7) % 211 - 100);
}

static inline void *alloc_aligned(size_t bytes, unsigned int alignment)
{
    return stream_test_alloc(bytes, (size_t)alignment, -1);
}

/* The two entry families: PCM in / out and spectrum in / out (_freq). */
typedef enum AinrFamily { FAM_PCM = 0, FAM_FREQ = 1 } AinrFamily;

static inline const char *ainr_family_name(AinrFamily f) { return f == FAM_PCM ? "pcm" : "freq"; }

static inline int ainr_family_get_size(AinrFamily f, const AinrConfig *cfg, StreamMemReq *req)
{
    return f == FAM_PCM ? ainr_get_mem_size(cfg, req) : ainr_get_mem_size_freq(cfg, req);
}

/* Init through the family's entry over `t`; the context (an AinrCtx or an AinrFreqCtx) goes to *ctx_out, NULL when refused.
 * It starts as junk, so a path that forgets to clear it is caught. */
static inline int ainr_family_init(AinrFamily f, const AinrConfig *cfg, const ErbTables *t, void *pool, size_t bytes,
                                   void **ctx_out)
{
    static char junk;
    int rc;
    if (f == FAM_PCM) {
        AinrCtx *c = (AinrCtx *)(void *)&junk;
        rc = ainr_init_t(cfg, t, pool, bytes, &c);
        *ctx_out = c;
    } else {
        AinrFreqCtx *c = (AinrFreqCtx *)(void *)&junk;
        rc = ainr_init_freq_t(cfg, t, pool, bytes, &c);
        *ctx_out = c;
    }
    return rc;
}

#endif /* AINR_TEST_FIXTURE_H */
