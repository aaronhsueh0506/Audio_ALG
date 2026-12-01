"""DeepVQE-S: the host's ccm_up conv in C equals its Python twin.

The graph ends at the input of the model's last conv; ``deepvqe_ccm_up_process``
(lib/aiaec/deepvqe_s/deepvqe_process.c) runs that conv over the last four
heads, shuffles it to the CCM taps and drops the columns past the spectrum,
as ``DeepVqeHostTail`` (AIAEC/_streaming_export.py) does. Random weights and
heads make every alignment visible: the time order of the window, the
frequency padding, the sub-pixel mapping and the dropped last bin.

``deepvqe_prepost_post_frame`` reads frame ``slot`` of a channel-major
``[1, 32, N, F1]`` head; an N-frame call must give the outputs of N one-frame
calls, and both must equal the Python CCM applied to the Python taps.
"""

import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from AIAEC._streaming_export import (
    DEEPVQE_CCM_UP_SHAPE,
    DeepVqeHostTail,
    ccm_up_weights_bytes,
    read_ccm_up_weights,
)
from AIAEC.aiaec_common import apply_causal_tf_filter


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_THIS_DIR, '..', '..')
_DEEPVQE_DIR = os.path.join(_ROOT, 'lib', 'aiaec', 'deepvqe_s')
_AC_DIR = os.path.abspath(
    os.path.join(_THIS_DIR, '..', '..', '..', 'audiolib', 'common'))
_AC_INCLUDE = os.path.join(_AC_DIR, 'include')

# float32 sums of 384 products in another order than torch's: measured
# worst 3e-7 relative to the taps' scale; the bound leaves room for other
# compilers without hiding a misaligned tap (those are O(1) off).
_TOLERANCE = 2e-5

_DRIVER = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "deepvqe_prepost.h"

/* argv: mode (conv | post), n_bins, frames, frames_per_call; stdin: the weights, then `frames` heads of
 * [32][head_bins] floats, then (post) `frames` mic spectra re[n_bins] im[n_bins]; stdout: per frame the taps
 * (conv) or the enhanced re[n_bins] im[n_bins] (post). */
static int read_all(float *dst, size_t n) { return fread(dst, sizeof(float), n, stdin) == n ? 0 : -1; }

int main(int argc, char **argv) {
    int n_bins, frames, n, f, k, c;
    size_t hb, head_frame;
    float *weights, *heads, *taps;
    if (argc != 5) return 2;
    n_bins = atoi(argv[2]);
    frames = atoi(argv[3]);
    n = atoi(argv[4]);
    hb = (size_t)deepvqe_head_bins(n_bins);
    head_frame = (size_t)DEEPVQE_HEAD_CHANNELS * hb;
    weights = malloc((size_t)DEEPVQE_CCM_UP_WEIGHTS * sizeof(float));
    heads = malloc((size_t)frames * head_frame * sizeof(float));
    taps = malloc((size_t)n_bins * DEEPVQE_CCM_TAP_FLOATS * sizeof(float));
    if (!weights || !heads || !taps) return 3;
    if (read_all(weights, (size_t)DEEPVQE_CCM_UP_WEIGHTS) || read_all(heads, (size_t)frames * head_frame)) return 4;
    if (strcmp(argv[1], "conv") == 0) {
        DeepVqeCcmUpState s;
        float *window = calloc(deepvqe_ccm_up_window_floats(n_bins), sizeof(float));
        float *conv = calloc(deepvqe_ccm_up_scratch_floats(n_bins), sizeof(float));
        if (!window || !conv || deepvqe_ccm_up_init(&s, n_bins, weights, window, conv) != 0) return 5;
        for (f = 0; f < frames; ++f) {
            deepvqe_ccm_up_process(&s, heads + (size_t)f * head_frame, hb, taps);
            fwrite(taps, sizeof(float), (size_t)n_bins * DEEPVQE_CCM_TAP_FLOATS, stdout);
        }
        return 0;
    } else {
        DeepVqeGridSpec spec = { 16000, 2 * (n_bins - 1), 32, n };
        DeepVqeGrid grid;
        DeepVqePrepostConfig cfg;
        DeepVqePrepostMemReq req;
        DeepVqePrepost *p;
        DeepVqePrepostInputs in;
        DeepVqePrepostOutputs out;
        float *mic = malloc((size_t)frames * 2u * (size_t)n_bins * sizeof(float));
        float *re = malloc((size_t)n_bins * sizeof(float)), *im = malloc((size_t)n_bins * sizeof(float));
        void *pool;
        if (!mic || !re || !im || read_all(mic, (size_t)frames * 2u * (size_t)n_bins)) return 6;
        if (deepvqe_grid_make(&grid, &spec) != DEEPVQE_GRID_OK) return 7;
        deepvqe_prepost_config_defaults(&cfg, &grid);
        cfg.ccm_up_weights = weights;
        if (deepvqe_prepost_get_mem_size(&cfg, &req) != 0) return 8;
        if (posix_memalign(&pool, req.alignment, (size_t)req.bytes) != 0) return 9;
        p = deepvqe_prepost_init_ex(pool, (size_t)req.bytes, &cfg, &req);
        if (!p) return 10;
        for (f = 0; f + n <= frames; f += n) {
            deepvqe_prepost_views(p, &in, &out);
            /* The accelerator's head: channel c, slot k of the call at (c * N + k) * head_bins. */
            for (c = 0; c < DEEPVQE_HEAD_CHANNELS; ++c)
                for (k = 0; k < n; ++k)
                    memcpy(out.head + ((size_t)c * (size_t)n + (size_t)k) * hb,
                           heads + (size_t)(f + k) * head_frame + (size_t)c * hb, hb * sizeof(float));
            if (deepvqe_prepost_validate_run(p) != 0) return 11;
            for (k = 0; k < n; ++k) {
                const float *m = mic + (size_t)(f + k) * 2u * (size_t)n_bins;
                if (deepvqe_prepost_post_frame(p, k, m, m + n_bins, re, im) != DEEPVQE_PREPOST_OK) return 12;
                fwrite(re, sizeof(float), (size_t)n_bins, stdout);
                fwrite(im, sizeof(float), (size_t)n_bins, stdout);
            }
        }
        return 0;
    }
}
'''


@pytest.fixture(scope='module')
def audio_common_lib():
    if shutil.which('make') is None:
        pytest.skip('no make available')
    subprocess.run(['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'lib'],
                   check=True, capture_output=True)
    out = subprocess.run(
        ['make', '-s', '-C', _AC_DIR, 'BACKEND=ne10', 'print-lib-path'],
        check=True, capture_output=True, text=True)
    lib = out.stdout.strip().splitlines()[-1]
    assert os.path.isfile(lib), lib
    return lib


@pytest.fixture(scope='module', params=['native', 'scalar'])
def driver(request, tmp_path_factory, audio_common_lib):
    cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if cc is None:
        pytest.skip('no C compiler available')
    work = tmp_path_factory.mktemp('deepvqe_ccm_up_' + request.param)
    source = work / 'driver.c'
    source.write_text(_DRIVER, encoding='utf-8')
    executable = work / 'driver'
    flags = (['-DSIMD_KERNELS_FORCE_SCALAR'] if request.param == 'scalar'
             else [])
    subprocess.run(
        [cc, '-O2', '-std=c11', '-D_POSIX_C_SOURCE=200112L', '-Wall',
         '-Wextra', '-Wpedantic', '-Werror', '-ffp-contract=off',
         '-fno-math-errno', *flags, '-I', _DEEPVQE_DIR, '-I', _AC_INCLUDE,
         '-I', _AC_DIR, str(source),
         os.path.join(_DEEPVQE_DIR, 'deepvqe_prepost.c'),
         os.path.join(_DEEPVQE_DIR, 'deepvqe_process.c'),
         audio_common_lib, '-lm', '-o', str(executable)],
        check=True, capture_output=True)
    return executable


def _case(n_bins, frames, seed):
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal(DEEPVQE_CCM_UP_SHAPE).astype(np.float32)
    weights *= 0.05
    width = (n_bins + 1) // 2
    heads = rng.standard_normal((frames, 32, width)).astype(np.float32)
    return weights, heads


def _run(driver, mode, n_bins, frames, n, payload):
    done = subprocess.run([str(driver), mode, str(n_bins), str(frames),
                           str(n)], input=payload, capture_output=True)
    assert done.returncode == 0, done.returncode
    return np.frombuffer(done.stdout, dtype=np.float32)


def _python_taps(weights, heads, n_bins):
    tail = DeepVqeHostTail(weights, n_bins)
    head = torch.from_numpy(heads).permute(1, 0, 2)[None]   # [1, 32, T, F1]
    return tail.step(head)[0].numpy()                       # [T, bins, 18]


@pytest.mark.parametrize('n_bins', [129, 257, 513])
def test_the_c_conv_gives_the_python_taps(driver, n_bins):
    frames = 7   # past the four-frame window
    weights, heads = _case(n_bins, frames, n_bins)
    got = _run(driver, 'conv', n_bins, frames, 1,
               weights.tobytes() + heads.tobytes())
    want = _python_taps(weights, heads, n_bins)
    got = got.reshape(want.shape)
    scale = float(np.abs(want).max())
    assert np.abs(got - want).max() <= _TOLERANCE * scale
    # Not a vacuous match: the taps move from frame to frame and the window
    # matters (frame 0 sees zeros before it, frame 4 does not).
    assert np.abs(want[4] - want[0]).max() > 0.1 * scale


@pytest.mark.parametrize('frames_per_call', [1, 4])
def test_post_frame_reads_slot_k_of_a_packed_head_and_applies_the_ccm(
        driver, frames_per_call):
    n_bins, frames = 257, 8
    weights, heads = _case(n_bins, frames, 11)
    rng = np.random.default_rng(12)
    mic = rng.standard_normal((frames, 2, n_bins)).astype(np.float32)
    out = _run(driver, 'post', n_bins, frames, frames_per_call,
               weights.tobytes() + heads.tobytes() + mic.tobytes())
    out = out.reshape(frames, 2, n_bins)
    taps = torch.from_numpy(_python_taps(weights, heads, n_bins)).reshape(
        1, frames, n_bins, 3, 3, 2)
    taps = torch.complex(taps[..., 0], taps[..., 1])
    spectrum = torch.complex(torch.from_numpy(mic[:, 0]),
                             torch.from_numpy(mic[:, 1]))[None]
    want = apply_causal_tf_filter(spectrum, taps, 3, 1)[0].numpy()
    scale = float(np.abs(want).max())
    assert np.abs(out[:, 0] - want.real).max() <= _TOLERANCE * scale
    assert np.abs(out[:, 1] - want.imag).max() <= _TOLERANCE * scale


def test_n_frames_per_call_equal_n_one_frame_calls(driver):
    n_bins, frames = 129, 8
    weights, heads = _case(n_bins, frames, 21)
    mic = np.random.default_rng(22).standard_normal(
        (frames, 2, n_bins)).astype(np.float32)
    payload = weights.tobytes() + heads.tobytes() + mic.tobytes()
    one = _run(driver, 'post', n_bins, frames, 1, payload)
    four = _run(driver, 'post', n_bins, frames, 4, payload)
    assert np.array_equal(one, four)


def test_the_weights_file_round_trips(tmp_path):
    weights, _ = _case(129, 1, 31)
    path = tmp_path / 'model.ccm_up.bin'
    path.write_bytes(ccm_up_weights_bytes(weights))
    assert np.array_equal(read_ccm_up_weights(str(path)), weights)
    raw = path.read_bytes()
    assert np.frombuffer(raw[:16], dtype='<i4').tolist() == [36, 32, 4, 3]
    path.write_bytes(raw + b'\0')
    with pytest.raises(ValueError):
        read_ccm_up_weights(str(path))
    bad = weights.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        ccm_up_weights_bytes(bad)
