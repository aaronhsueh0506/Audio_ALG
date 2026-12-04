/* Stand-in inverse ERB tables for the dfn2_stream tests: partitions of unity (every bin's band weights sum to exactly
 * 1.0f), as dfn2_stream_init requires; not the model's ERB matrices. */
#ifndef DFN2_STREAM_TEST_ERB_FIXTURE_H
#define DFN2_STREAM_TEST_ERB_FIXTURE_H

#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dfn2_grid.h"

/* The model of the tests' grids: 1 is the mask-only model (the Makefile builds every test once per value). */
#ifndef DFN2_TEST_MASK_ONLY
#define DFN2_TEST_MASK_ONLY 0
#endif

/* The model fields of a test spec: the full model's deep filter (df_order 5 with `df_lookahead`) or the mask-only
 * model's (none). */
static inline void dfn2_test_spec_model(DFN2GridSpec *spec, int df_lookahead)
{
    spec->mask_only = DFN2_TEST_MASK_ONLY;
    spec->df_order = DFN2_TEST_MASK_ONLY ? 0 : 5;
    spec->df_lookahead = DFN2_TEST_MASK_ONLY ? 0 : df_lookahead;
}

/* The grid of a test: df_bins 96, the sample rate, fft size and band count, the mask and deep-filter lookaheads
 * (dfn2_test_spec_model) and frames per call. Exits 2 when the grid is refused. */
static inline void dfn2_test_grid(DFN2Grid *g, int sr, int fft, int n_erb, int mask_lookahead, int df_lookahead,
                                  int frames_per_call)
{
    DFN2GridSpec spec;
    memset(&spec, 0, sizeof spec);
    spec.sample_rate = sr; spec.n_fft = fft; spec.n_erb = n_erb; spec.df_bins = 96;
    spec.mask_lookahead = mask_lookahead;
    spec.frames_per_call = frames_per_call;
    dfn2_test_spec_model(&spec, df_lookahead);
    if (dfn2_grid_make(&spec, g) != DFN2_GRID_OK) {
        fprintf(stderr, "grid_make refused %d Hz / %d, n_erb %d, L=%d D=%d N=%d\n", sr, fft, n_erb, mask_lookahead,
                df_lookahead, frames_per_call);
        exit(2);
    }
}

/* A scratch file name in the system temp directory, created here with O_EXCL (mode 0600) so a planted symlink is refused,
 * not followed; the caller rewrites and unlinks it. Exits on failure. */
static inline void erb_fixture_scratch_path(char *out, size_t cap, const char *tag)
{
    int attempt;
    for (attempt = 0; attempt < 64; ++attempt) {
        int fd;
        if (snprintf(out, cap, "/tmp/%s_%d_%d.bin", tag, (int)getpid(), attempt) >= (int)cap) break;
        fd = open(out, O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) { close(fd); return; }
    }
    fprintf(stderr, "cannot create a scratch file for %s\n", tag);
    exit(2);
}

/* Band 0 owns every bin. band_major [n_erb][n_bins]. */
static inline void erb_fixture_unit_inv(float *inv_band_major, int n_bins, int n_erb)
{
    size_t k, total = (size_t)n_bins * (size_t)n_erb;
    for (k = 0; k < total; ++k) inv_band_major[k] = k < (size_t)n_bins ? 1.0f : 0.0f;
}

/* Every bin k splits 0.75 / 0.25 between bands k % n_erb and (k + 1) % n_erb (exact in float); not symmetric in bins and
 * bands, so a transposed read differs. band_major 1 lays it out [n_erb][n_bins], 0 as [n_bins][n_erb]. */
static inline void erb_fixture_split_inv(float *inv, int n_bins, int n_erb, int band_major)
{
    const size_t bin_step = band_major ? 1u : (size_t)n_erb;
    const size_t band_step = band_major ? (size_t)n_bins : 1u;
    int k;
    for (k = 0; k < n_bins * n_erb; ++k) inv[k] = 0.0f;
    for (k = 0; k < n_bins; ++k) {
        inv[(size_t)(k % n_erb) * band_step + (size_t)k * bin_step] = 0.75f;
        inv[(size_t)((k + 1) % n_erb) * band_step + (size_t)k * bin_step] = 0.25f;
    }
}

/* The pattern tables: fwd[i] = (i % 17) * 0.01 over the n_bins * n_erb bin-major values, and the 0.75 / 0.25 split as the
 * band-major inverse. */
static inline void erb_fixture_pattern(float *fwd, float *inv_band_major, int n_bins, int n_erb)
{
    size_t i, total = (size_t)n_bins * (size_t)n_erb;
    for (i = 0; i < total; ++i) fwd[i] = (float)(i % 17) * 0.01f;
    erb_fixture_split_inv(inv_band_major, n_bins, n_erb, 1);
}

#endif /* DFN2_STREAM_TEST_ERB_FIXTURE_H */
