"""The lookahead pair is guarded where it is chosen: at run time, in both C families.

In DeepFilterNet2 and DeepFilterNet3 alike the pair is a field of the grid the application
builds (``dfn2_grid_make`` / ``dfn3_grid_make``), so the library holds no pair: no ``-D`` flag
selects it and no link-time or compile-time check can see it. What guards it:

* Run time. The grid maker accepts exactly the pairs the model constructor accepts (``mask`` in
  0..2, ``df`` in 0..order-1, ``df`` 0 when mask-only) and names the range that fails for any
  other; a pool sized for another pair is refused by ``dfn2_prepost_init_ex`` (the pool hash
  folds the whole grid), a model-I/O descriptor of another pair by ``dfn2_life_model_run_frame``,
  and a grid whose pair fields were edited by hand by every entry point that takes one.
* One build (DeepFilterNet2). The full and the mask-only model are the same objects: the grid's
  ``mask_only`` field picks the model at run time, so no unit carries a variant or pair symbol,
  and objects built under any test flag link with any other and run both models.
* The pair that ``tests/dfn2_test_grid.h`` and ``pipelines/dfn/tests/dfn_test_grid.h`` (the test
  programs' own grid headers: the library and the pipelines read neither) use when no flag is
  given is config.ini's, so the build with no override is the shipped model's.
"""

import configparser
import re
import subprocess
import sys

import pytest

import dfn_pairs

DFN2 = 'DeepFilterNet2'
DFN3 = 'DeepFilterNet3'

_KINDS = ('process', 'model_io', 'prepost')
_GC_LINK = '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections'


# ---------------------------------------------------------------------------
# DeepFilterNet2: the pair is a run-time grid field
# ---------------------------------------------------------------------------

_DFN2_MAIN = r'''
#include "dfn2_prepost.h"

/* Both models from the same objects: the grid's mask_only picks one at run time. */
static int one_model(int mask_only) {
    DFN2GridSpec spec = {
        .sample_rate = 16000, .n_fft = 256, .n_erb = 24, .df_bins = 96, .df_order = 5,
        .mask_lookahead = 1, .df_lookahead = mask_only ? 0 : 1, .frames_per_call = 1, .mask_only = mask_only,
    };
    DFN2Grid grid;
    DFN2PrepostConfig config;
    DFN2PrepostMemReq request;
    static DFN2ModelIOState io;
    static const float erb[24];
    static const float spec_feat[2 * 96];
    static const float fwd[129 * 24];
    static const float inv[24 * 129];
    static _Alignas(16) float block[4096];
    if (dfn2_grid_make(&grid, &spec) != 0 || grid.mask_only != mask_only) return 1;
    if (dfn2_model_io_layout_version(&grid) != (mask_only ? 9u : 8u)) return 1;
    if (dfn2_model_io_mem_size(&grid) > sizeof block) return 1;
    if (dfn2_model_io_init(&io, block, sizeof block, &grid, NULL, 0, NULL, 0) != 0) return 1;
    (void)dfn2_model_io_push_features(&io, erb, spec_feat);
    if (dfn2_prepost_config_defaults(&config, &grid) != 0) return 1;
    config.erb_fwd = fwd;
    config.erb_inv = inv;
    return dfn2_prepost_get_mem_size(&config, &request) == 0 ? 0 : 1;
}

int main(void) { return one_model(0) || one_model(1); }
'''


@pytest.fixture(scope='module')
def dfn2_objects(tmp_path_factory):
    """The three DFN2 units and the main above, compiled once with sections split so a
    garbage-collecting link is exercised. No flag reaches the units: the model and the lookahead
    pair are run-time grid fields."""
    reason = dfn_pairs.require_toolchain()
    if reason:
        pytest.skip(reason)
    work = tmp_path_factory.mktemp('dfn2_build_link')
    main = work / 'main2.c'
    main.write_text(_DFN2_MAIN)
    built = {}
    for kind in _KINDS + ('main',):
        source = main if kind == 'main' else dfn_pairs.source_path(DFN2, kind)
        target = work / ('%s.o' % kind)
        subprocess.run(
            ['cc', *dfn_pairs.house_cflags(), '-ffunction-sections', '-fdata-sections', '-c',
             str(source), '-o', str(target)],
            check=True, capture_output=True)
        built[kind] = target
    return work, built


@pytest.mark.parametrize('gc', [False, True], ids=['plain', 'gc_sections'])
def test_dfn2_one_build_runs_both_models(dfn2_objects, gc):
    """One set of objects links (plain and with a garbage-collecting link) and runs the full and
    the mask-only model: the model is the grid's ``mask_only`` field, read at run time, and so is
    the lookahead pair (refused at run time, below)."""
    work, built = dfn2_objects
    exe = work / ('link_%s' % ('gc' if gc else 'plain'))
    command = ['cc', str(built['main']), *[str(built[kind]) for kind in _KINDS],
               dfn_pairs.audio_common_lib(), '-lm', '-o', str(exe)]
    if gc:
        command[1:1] = [_GC_LINK]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert subprocess.run([str(exe)]).returncode == 0


def test_no_dfn2_unit_carries_a_variant_or_pair_symbol(dfn2_objects):
    """``nm``: no unit defines or wants a ``dfn2_variant_*`` symbol and no symbol names the
    lookahead pair -- the model and the pair are run-time grid fields."""
    work, built = dfn2_objects
    defines = {'process': 'dfn2_grid_make', 'model_io': 'dfn2_model_io_init',
               'prepost': 'dfn2_prepost_get_mem_size'}
    for kind in _KINDS:
        listing = subprocess.run(['nm', str(built[kind])], capture_output=True, text=True,
                                 check=True).stdout
        assert defines[kind] in listing, (kind, listing)   # the listing is the unit's own
        assert 'dfn2_variant_' not in listing, kind
        assert 'lookahead_mask' not in listing, kind


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    """``probe(std, flags, cxx)``: the grid probe of ``dfn_pairs``, built once
    per language mode and build."""
    reason = dfn_pairs.require_toolchain()
    if reason:
        pytest.skip(reason)
    cache = {}

    def build(std='c11', flags=(), cxx=False):
        key = (std, tuple(flags), cxx)
        if key not in cache:
            cache[key] = dfn_pairs.build_dfn2_grid_probe(
                tmp_path_factory.mktemp('grid_probe'), std, flags, cxx)
        return cache[key]

    return build


# The signal grids the pair check runs on: the pair rules do not depend on
# them, and the three presets of the test header are the grids that exist.
_GRIDS = ((48000, 1024, 32, 96), (32000, 512, 28, 96), (16000, 256, 24, 96))


def _expected_status(codes, pair, mask_only=False):
    """The refusal the pair rules give: mask 0..2 first, then df 0..4 (0 when
    mask-only). The ring has no bound."""
    if not 0 <= pair[0] <= 2:
        return codes['ERR_MASK_LOOKAHEAD']
    if not 0 <= pair[1] <= (0 if mask_only else 4):
        return codes['ERR_DF_LOOKAHEAD']
    return codes['OK']


@pytest.mark.parametrize('std', ['c11', 'gnu99'])
def test_dfn2_grid_make_accepts_exactly_the_pairs_the_model_accepts(probe, std):
    """The run-time replacement of the header ``#error``: ``dfn2_grid_make``
    accepts exactly the pairs the model constructor accepts, on every signal
    grid, refuses the rest by the range that fails, derives the ring
    ``max(df_order, mask + df + 1)`` and leaves the grid alone on a refusal."""
    codes = dfn_pairs.dfn2_status_codes()
    accepted = set(dfn_pairs.accepted_pairs(DFN2))
    exe = probe(std, [])
    for grid in _GRIDS:
        result = dfn_pairs.run_dfn2_grid_probe(exe, grid)
        ok = {pair for pair, row in result.items() if row[0] == codes['OK']}
        assert ok == accepted, (grid, sorted(ok ^ accepted))
        for pair, (status, ring, valid, untouched, text) in result.items():
            assert untouched, (grid, pair)
            assert status == _expected_status(codes, pair), (grid, pair, text)
            if status == codes['OK']:
                assert ring == dfn_pairs.dfn2_ring(pair), (grid, pair)
                assert valid == codes['OK'], (grid, pair)


@pytest.mark.parametrize('std', ['c11', 'gnu99'])
def test_dfn3_grid_make_accepts_exactly_the_pairs_the_model_accepts(tmp_path, std):
    """The same rule for DeepFilterNet3, whose pair is also a run-time grid field: the
    15 pairs of the model constructor are accepted, the rest named by the range that
    fails, and the grid is left alone on a refusal."""
    if dfn_pairs.require_toolchain():
        pytest.skip('C compiler unavailable')
    codes = dfn_pairs.grid_status_codes(DFN3)
    accepted = set(dfn_pairs.accepted_pairs(DFN3))
    assert len(accepted) == 15
    exe = dfn_pairs.build_grid_probe(tmp_path, std, family=DFN3)
    for grid in _GRIDS[:1]:
        result = dfn_pairs.run_grid_probe(exe, grid, family=DFN3)
        ok = {pair for pair, row in result.items() if row[0] == codes['OK']}
        assert ok == accepted, (grid, sorted(ok ^ accepted))
        for pair, (status, ring, valid, untouched, text) in result.items():
            assert untouched, (grid, pair)
            assert status == _expected_status(codes, pair), (grid, pair, text)
            if status == codes['OK']:
                assert valid == codes['OK'], (grid, pair)


def test_dfn2_mask_only_grid_has_no_deep_filter_lookahead(probe):
    """With a mask-only grid (``DFN2GridSpec.mask_only``, the probe's ``-DDFN2_TEST_MASK_ONLY=1``)
    there is no deep filter to look ahead for: a
    nonzero df_lookahead is ERR_DF_LOOKAHEAD and the ring is the noisy ring
    ``mask + 1``, whatever the mask lookahead."""
    codes = dfn_pairs.dfn2_status_codes()
    result = dfn_pairs.run_dfn2_grid_probe(probe('c11', [dfn_pairs.MASK_ONLY_FLAG]))
    for pair, (status, ring, valid, untouched, text) in result.items():
        assert untouched, pair
        assert status == _expected_status(codes, pair, True), (pair, text)
        if status == codes['OK']:
            assert pair[1] == 0 and ring == pair[0] + 1
            assert valid == codes['OK']
    assert {pair for pair, row in result.items() if row[0] == codes['OK']} == {
        (0, 0), (1, 0), (2, 0)}


def test_dfn2_grid_check_also_holds_when_called_from_cpp(probe):
    """The same sweep from a C++ translation unit (the headers' linkage) gives
    the same answers as the C one."""
    from_c = dfn_pairs.run_dfn2_grid_probe(probe('c11', []))
    from_cpp = dfn_pairs.run_dfn2_grid_probe(probe('c++11', [], cxx=True))
    assert from_cpp == from_c
    assert {pair for pair, row in from_cpp.items() if row[0] == 0} == set(
        dfn_pairs.accepted_pairs(DFN2))


# The run-time guards that stand in for the link error: one program drives every pair
# against every pair.
_GUARD_DRIVER = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dfn2_prepost.h"
#include "tests/dfn2_lifecycle_driver.h"

#define SR 16000
#define N_FFT 256
#define N_ERB 24
#define DF_BINS 96
#define N_BINS (N_FFT / 2 + 1)
#define MAX_PAIRS 32

typedef struct {
    DFN2Grid grid;
} Pair;

static float erb_fwd[N_BINS * N_ERB];
static float erb_inv[N_ERB * N_BINS];
static float zero_bins[N_BINS];
static DFN2State state_scratch;
static DFN2ModelIOState io_scratch;
static int infer_calls;

#ifndef DFN2_TEST_MASK_ONLY
#define DFN2_TEST_MASK_ONLY 0   /* the full model; the mask-only build passes -DDFN2_TEST_MASK_ONLY=1 */
#endif

static DFN2GridSpec spec_for(int mask, int df)
{
    DFN2GridSpec spec = {
        .sample_rate = SR, .n_fft = N_FFT, .n_erb = N_ERB, .df_bins = DF_BINS, .df_order = @ORDER@,
        .mask_lookahead = mask, .df_lookahead = df, .frames_per_call = 1, .mask_only = DFN2_TEST_MASK_ONLY,
    };
    return spec;
}

static int infer(void *user, const DFN2PrepostInputs *in,
                 DFN2PrepostOutputs *out)
{
    size_t i;
    (void)user;
    (void)in;
    ++infer_calls;
    for (i = 0; i < out->erb_mask_elements; ++i) out->erb_mask[i] = 1.0f;
#if !DFN2_TEST_MASK_ONLY
    for (i = 0; i < out->coefs_elements; ++i) out->coefs[i] = 0.0f;
    for (i = 0; i < out->alpha_elements; ++i) out->alpha[i] = 0.0f;
#endif
    return 0;
}

static int make_config(DFN2PrepostConfig *cfg, const DFN2Grid *grid)
{
    int k;
    if (dfn2_prepost_config_defaults(cfg, grid) != 0) return -1;
    for (k = 0; k < N_BINS * N_ERB; ++k) erb_fwd[k] = 0.01f;
    for (k = 0; k < N_BINS; ++k) erb_inv[k] = 1.0f;   /* band 0 owns every bin: a partition of unity */
    cfg->erb_fwd = erb_fwd;
    cfg->erb_inv = erb_inv;
    return 0;
}

static void *aligned_pool(size_t bytes, void **raw)
{
    unsigned char *p = (unsigned char *)malloc(bytes + DFN2_PREPOST_ALIGNMENT);
    *raw = p;
    if (!p) return NULL;
    return p + (DFN2_PREPOST_ALIGNMENT -
                (size_t)((uintptr_t)p % DFN2_PREPOST_ALIGNMENT)) %
                   DFN2_PREPOST_ALIGNMENT;
}

/* A pool sized by one pair offered to another: the descriptor has the right
 * size and only the identity (the hash) can tell them apart. */
static void stale_pool(const Pair *a, const Pair *b)
{
    DFN2PrepostConfig ca, cb;
    DFN2PrepostMemReq ra, rb, stale;
    void *raw = NULL, *pool;
    int by_stale, by_exact, by_plain;
    if (make_config(&ca, &a->grid) || make_config(&cb, &b->grid) ||
        dfn2_prepost_get_mem_size(&ca, &ra) ||
        dfn2_prepost_get_mem_size(&cb, &rb)) {
        printf("stale error\n");
        return;
    }
    stale = ra;
    stale.bytes = rb.bytes;
    pool = aligned_pool((size_t)rb.bytes, &raw);
    by_stale = dfn2_life_init_ex(pool, (size_t)rb.bytes, &cb, &stale) != NULL;
    by_exact = dfn2_life_init_ex(pool, (size_t)rb.bytes, &cb, &rb) != NULL;
    by_plain = dfn2_life_init_ex(pool, (size_t)rb.bytes, &cb, NULL) != NULL;
    printf("stale a=%d/%d b=%d/%d same_hash=%d same_bytes=%d stale=%d exact=%d "
           "plain=%d\n",
           a->grid.mask_lookahead, a->grid.df_lookahead,
           b->grid.mask_lookahead, b->grid.df_lookahead,
           ra.build_flags_hash == rb.build_flags_hash, ra.bytes == rb.bytes,
           by_stale, by_exact, by_plain);
    free(raw);
}

/* A descriptor made for one pair against an instance of another, through the
 * accelerator callback boundary. */
static void descriptor(const Pair *a, const Pair *b)
{
    DFN2ModelIoDescriptor da, db;
    DFN2PrepostConfig cb;
    DFN2Model model;
    DFN2Prepost *p;
    int valid, run1, run2 = -9, calls1, calls2, i, ready = 0, bad = 0;
    if (dfn2_model_io_descriptor_default(&a->grid, &da) ||
        dfn2_model_io_descriptor_default(&b->grid, &db) ||
        make_config(&cb, &b->grid) || !(p = dfn2_life_create(&cb))) {
        printf("descriptor error\n");
        return;
    }
    valid = dfn2_model_io_descriptor_validate(&b->grid, &da);
    /* the first mask_lookahead hops carry no job: pre_process returns 0, no frame opens (frame_open is refused) and
     * the generation stays; the next one is the first real frame, left open for the callback boundary */
    for (i = 0; i < b->grid.mask_lookahead; ++i) {
        DFN2PrepostInputs in;
        DFN2PrepostOutputs out;
        unsigned gen = dfn2_prepost_state_generation(p);
        if (dfn2_life_pre_process_freq(p, zero_bins, zero_bins) != 0 ||
            dfn2_life_frame_open(p, &in, &out) != -1 || dfn2_prepost_state_generation(p) != gen)
            bad = 1;
    }
    ready = dfn2_life_pre_process_freq(p, zero_bins, zero_bins);
    if (bad) ready = -1;
    memset(&model, 0, sizeof model);
    model.infer = infer;
    model.io_descriptor = &da;
    infer_calls = 0;
    run1 = dfn2_life_model_run_frame(&model, p);
    calls1 = infer_calls;
    if (run1 == -1) {
        /* The frame is still open: the matching descriptor runs it. */
        model.io_descriptor = &db;
        run2 = dfn2_life_model_run_frame(&model, p);
    }
    calls2 = infer_calls;
    printf("descriptor a=%d/%d b=%d/%d valid=%d ready=%d run1=%d calls1=%d "
           "run2=%d calls2=%d\n",
           a->grid.mask_lookahead, a->grid.df_lookahead,
           b->grid.mask_lookahead, b->grid.df_lookahead, valid, ready, run1,
           calls1, run2, calls2);
    dfn2_life_destroy(p);
}

static void edited(const Pair *a, const char *what, const DFN2Grid *g)
{
    DFN2PrepostConfig cfg;
    DFN2ModelIoDescriptor d;
    /* blocks of the right size for the unedited grid: the grid is what is refused */
    size_t state_bytes = dfn2_state_mem_size(&a->grid), io_bytes = dfn2_model_io_mem_size(&a->grid);
    void *state_block = malloc(state_bytes + 16), *io_block = malloc(io_bytes + 16);
    uintptr_t sb = ((uintptr_t)state_block + 15u) & ~(uintptr_t)15u;
    uintptr_t ib = ((uintptr_t)io_block + 15u) & ~(uintptr_t)15u;
    printf("edit a=%d/%d what=%s validate=%d config=%d state=%d io=%d "
           "descriptor=%d\n",
           a->grid.mask_lookahead, a->grid.df_lookahead, what,
           dfn2_grid_validate(g),
           dfn2_prepost_config_defaults(&cfg, g),
           dfn2_state_init(&state_scratch, (void *)sb, state_bytes, g),
           dfn2_model_io_init(&io_scratch, (void *)ib, io_bytes, g, NULL, 0, NULL, 0),
           dfn2_model_io_descriptor_default(g, &d));
    free(state_block);
    free(io_block);
}

/* A grid of one pair with a field of another written over it by hand: the
 * derived fields no longer follow from the given ones. */
static void hand_edited(const Pair *a)
{
    DFN2Grid g;
    char what[32];
    int k;
    edited(a, "none", &a->grid);
    for (k = 0; k <= 4; ++k) {
        if (k == a->grid.df_lookahead) continue;
        g = a->grid;
        g.df_lookahead = k;
        snprintf(what, sizeof what, "df:%d", k);
        edited(a, what, &g);
    }
    for (k = -1; k <= 3; k += 4) {
        g = a->grid;
        g.mask_lookahead = k;
        snprintf(what, sizeof what, "mask:%d", k);
        edited(a, what, &g);
    }
    for (k = -1; k <= 5; k += 6) {
        g = a->grid;
        g.df_lookahead = k;
        snprintf(what, sizeof what, "df:%d", k);
        edited(a, what, &g);
    }
    for (k = -1; k <= 1; k += 2) {
        g = a->grid;
        g.ring += k;
        snprintf(what, sizeof what, "ring:%+d", k);
        edited(a, what, &g);
    }
    g = a->grid;
    g.df_history += 1;
    edited(a, "history+1", &g);
}

int main(void)
{
    Pair pairs[MAX_PAIRS];
    int count = 0, mask, df, a, b;
    for (mask = 0; mask <= 2; ++mask) {
        for (df = 0; df <= 4; ++df) {
            const DFN2GridSpec spec = spec_for(mask, df);
            int status = dfn2_grid_make(&pairs[count].grid, &spec);
            if (status != DFN2_GRID_OK) {
                printf("refused %d/%d %d\n", mask, df, status);
                continue;
            }
            ++count;
        }
    }
    printf("pairs %d\n", count);
    for (a = 0; a < count; ++a) {
        hand_edited(&pairs[a]);
        for (b = 0; b < count; ++b) {
            stale_pool(&pairs[a], &pairs[b]);
            descriptor(&pairs[a], &pairs[b]);
        }
    }
    return 0;
}
'''

# The accepted set by model, from the rule the grid states: mask 0..2, df 0..4
# (0 when mask-only).
_GUARD_BUILDS = {
    'full': ([], False),
    'mask_only': ([dfn_pairs.MASK_ONLY_FLAG], True),
}


def _guard_source():
    values = dfn_pairs.dfn2_spec_values()
    return _GUARD_DRIVER.replace('@ORDER@', str(values['df_order']))


@pytest.fixture(scope='module')
def guard_output(tmp_path_factory):
    reason = dfn_pairs.require_toolchain()
    if reason:
        pytest.skip(reason)
    lib = dfn_pairs.audio_common_lib()
    outputs = {}
    for build, (flags, _mask_only) in _GUARD_BUILDS.items():
        work = tmp_path_factory.mktemp('dfn2_guard_%s' % build)
        source = work / 'guard.c'
        source.write_text(_guard_source())
        exe = work / 'guard'
        subprocess.run(
            ['cc', *dfn_pairs.house_cflags(), *flags, str(source),
             *[str(dfn_pairs.source_path(DFN2, kind)) for kind in _KINDS],
             lib, '-lm', '-o', str(exe)],
            check=True, capture_output=True)
        done = subprocess.run([str(exe)], capture_output=True, text=True)
        assert done.returncode == 0, (build, done.stdout, done.stderr)
        outputs[build] = done.stdout.splitlines()
    return outputs


def _rows(lines, kind):
    """``[{key: value}]`` of the lines that start with ``kind``; a pair is
    ``(mask, df)`` and a value that is a number is an int."""
    rows = []
    for line in lines:
        if not line.startswith(kind + ' '):
            continue
        row = {}
        for token in line.split()[1:]:
            if '=' not in token:
                continue
            key, value = token.split('=', 1)
            if '/' in value:
                row[key] = tuple(int(part) for part in value.split('/'))
            else:
                try:
                    row[key] = int(value)
                except ValueError:
                    row[key] = value
        rows.append(row)
    return rows


def _guard_pairs(build):
    """The pairs the guard driver accepts for ``build``, from the rules."""
    _flags, mask_only = _GUARD_BUILDS[build]
    return sorted(
        (mask, df) for mask in range(3) for df in range(5)
        if _expected_status(dfn_pairs.dfn2_status_codes(), (mask, df),
                            mask_only) == 0)


@pytest.mark.parametrize('build', sorted(_GUARD_BUILDS))
def test_dfn2_pool_of_another_pair_is_refused(guard_output, build):
    """``dfn2_prepost_init_ex`` with the MemReq of another pair is refused: the
    pool hash folds the whole grid, lookahead pair included. The stale request
    here has the right size and every field but the hash equal to the real one,
    so only the hash can refuse it; the real request and no request at all still
    build. A pool of the same pair is accepted."""
    lines = guard_output[build]
    pairs = _guard_pairs(build)
    assert 'pairs %d' % len(pairs) in lines
    rows = _rows(lines, 'stale')
    assert len(rows) == len(pairs) ** 2
    for row in rows:
        same = row['a'] == row['b']
        assert row['same_hash'] == int(same), row
        assert row['stale'] == int(same), row
        assert row['exact'] == 1 and row['plain'] == 1, row
    refused = [row for row in rows if row['stale'] == 0]
    assert len(refused) == len(pairs) * (len(pairs) - 1) > 0


@pytest.mark.parametrize('build', sorted(_GUARD_BUILDS))
def test_dfn2_descriptor_of_another_pair_is_refused(guard_output, build):
    """A model-I/O descriptor made for another pair is refused by
    ``dfn2_model_io_descriptor_validate`` and so by ``dfn2_life_model_run_frame``
    before the accelerator callback is touched (-1, the frame stays open and
    the matching descriptor runs it); the descriptor of the instance's own pair
    runs the frame."""
    lines = guard_output[build]
    pairs = _guard_pairs(build)
    rows = _rows(lines, 'descriptor')
    assert len(rows) == len(pairs) ** 2
    for row in rows:
        same = row['a'] == row['b']
        assert row['ready'] == 1, row
        assert (row['valid'] == 0) == same, row
        assert row['run1'] == (1 if same else -1), row
        assert row['calls1'] == (1 if same else 0), row
        assert row['run2'] == (-9 if same else 1), row
        assert row['calls2'] == 1, row


@pytest.mark.parametrize('build', sorted(_GUARD_BUILDS))
def test_dfn2_grid_with_hand_edited_pair_fields_is_refused(
        guard_output, build):
    """A grid of one pair with a lookahead, the ring or the history written over
    by hand is refused by ``dfn2_grid_validate`` and by every entry point that
    takes a grid (config defaults, state init, model-I/O init, descriptor); the
    unedited grid of each pair is accepted by all of them."""
    lines = guard_output[build]
    pairs = _guard_pairs(build)
    rows = _rows(lines, 'edit')
    for pair in pairs:
        edits = [row['what'] for row in rows if row['a'] == pair]
        assert 'none' in edits and len(edits) >= 8, (pair, edits)
    for row in rows:
        if row['what'] == 'none':
            assert [row[key] for key in
                    ('validate', 'config', 'state', 'io', 'descriptor')] == [
                0, 0, 0, 0, 0], row
        else:
            assert row['validate'] != 0, row
            assert [row[key] for key in
                    ('config', 'state', 'io', 'descriptor')] == [-1] * 4, row


# The pipeline examples run the full model only, so their header is checked once; the AINR one
# for both models.
@pytest.mark.parametrize('header,mask_only', [
    pytest.param('AINR/tests/dfn2_test_grid.h', False, id='test_grid_header-full'),
    pytest.param('AINR/tests/dfn2_test_grid.h', True, id='test_grid_header-mask_only'),
    pytest.param('pipelines/dfn/tests/dfn_test_grid.h', False,
                 id='pipeline_test_grid_header-full')])
def test_dfn2_grid_header_defaults_are_the_pair_of_config_ini(
        header, mask_only):
    """The build with no override is the shipped model's: a one-sided edit of
    config.ini or of the header a program takes its grid from would change
    latency and tap alignment on the device only. The headers that give a
    test program its DFN2Grid (the AINR one and the pipelines' one, which is
    for the pipeline test programs only: pipelines and board samples build
    their grid with dfn2_grid_make()) run the shipped 48 kHz grid and the pair
    of config.ini when no flag is given; mask-only keeps the mask lookahead and
    has no deep filter (0)."""
    if dfn_pairs.require_toolchain():
        pytest.skip('C compiler unavailable')
    out = subprocess.run(
        ['cc', '-E', '-dM', '-x', 'c', '-I', str(dfn_pairs.AINR),
         '-I', str(dfn_pairs.c_dir(DFN2)),
         '-I', str(dfn_pairs.AUDIO_COMMON / 'include'),
         '-I', str(dfn_pairs.AUDIO_COMMON),
         *([dfn_pairs.MASK_ONLY_FLAG] if mask_only else []),
         str(dfn_pairs.AINR.parent / header)],
        check=True, capture_output=True, text=True).stdout
    macros = dict(re.findall(r'^#define\s+(DFN2_\w+)\s+(\d+)\s*$', out, re.M))
    mask, df = dfn_pairs.shipped_pair(DFN2)
    assert (int(macros['DFN2_MASK_LOOKAHEAD']),
            int(macros['DFN2_DF_LOOKAHEAD'])) == (mask, 0 if mask_only else df)

    cfg = configparser.ConfigParser()
    cfg.read(dfn_pairs.family_dir(DFN2) / 'config.ini')
    assert (int(macros['DFN2_SR']), int(macros['DFN2_N_FFT']),
            int(macros['DFN2_N_ERB']), int(macros['DFN2_DF_BINS'])) == (
        cfg.getint('signal', 'sr'), cfg.getint('signal', 'n_fft'),
        cfg.getint('model', 'n_erb'), cfg.getint('model', 'df_bins'))
