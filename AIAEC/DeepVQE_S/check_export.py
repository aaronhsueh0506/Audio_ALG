#!/usr/bin/env python3
r"""DeepVQE-S: does the exported graph compute the trained model (FP32)?

    python3 AIAEC/DeepVQE_S/check_export.py --checkpoint checkpoint.pth \
        --onnx calib/model.onnx --mic mic.wav --far far.wav

One recording, framed as the board frames it, runs through the training
forward (whole sequence), the streaming forward and the exported graph under
ONNX Runtime (FP32, one frame per call, carrying its own state) followed by
the host CCM. Each pair's difference is printed in dB; float rounding stays
below about -100 dB, and the exit status is 1 when a pair is above it.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from AIAEC._calibration_common import iter_blocks  # noqa: E402
from AIAEC._export_common import (  # noqa: E402
    file_sha256, load_checkpoint_model, set_alignment_depth)
from AIAEC._streaming_export import host_signal_inputs  # noqa: E402
from AIAEC.aiaec_common import apply_causal_tf_filter  # noqa: E402

MODEL = 'DeepVQE_S'
ROUNDING_DB = -100.0
DEFAULT_FRAMES = 1000


def _energy(x):
    """Energy per frame of a [1, T, ...] tensor (float64)."""
    return x[0].reshape(x.shape[1], -1).abs().double().square().sum(1)


def _ratio_db(err, den):
    """10 log10(err / den): -inf for no error, +inf for an error over a
    zero reference."""
    if den > 0:
        return float(10 * torch.log10(err.clamp_min(1e-300) / den))
    return float(np.inf if err > 0 else -np.inf)


def _row(label, a, b, den):
    """``a - b`` against the per-frame reference energy ``den``, in dB, over
    the recording and on its worst frame."""
    diff = a - b
    err = _energy(diff)
    per_frame = [_ratio_db(e, d) for e, d in zip(err, den)]
    k = int(np.argmax(per_frame))
    return {'label': label, 'max_abs': float(diff.abs().max()),
            'whole_db': _ratio_db(err.sum(), den.sum()),
            'worst_frame': k, 'worst_db': per_frame[k]}


def compare(checkpoint, onnx_path, mic, far, frames=DEFAULT_FRAMES):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(onnx_path, options,
                                   providers=['CPUExecutionProvider'])
    meta = session.get_modelmeta().custom_metadata_map
    if (meta.get('model_family') != MODEL
            or meta.get('input_feature_frames') != '1'):
        raise ValueError('%s is not a DeepVQE-S graph of one frame per call '
                         '(model_family %s, frames per call %s)' % (
                             onnx_path, meta.get('model_family'),
                             meta.get('input_feature_frames')))
    handoff = json.loads(meta['state_handoff'])
    inputs = {value.name: value.shape for value in session.get_inputs()}
    outputs = [value.name for value in session.get_outputs()]
    signals = [name for name in inputs if name not in handoff]
    head = next(name for name in outputs if name not in handoff.values())

    model, grid = load_checkpoint_model(MODEL, checkpoint)
    set_alignment_depth(model, int(meta['max_delay_frames']))
    model.eval()
    blocks = [block for block, _ in itertools.islice(
        iter_blocks(MODEL, model, grid, mic, far, 1), frames)]
    if not blocks:
        raise ValueError('%s gives no frame' % mic)
    raw = {name: torch.from_numpy(np.concatenate(
        [block[name] for block in blocks]))[None] for name in ('mic', 'far')}
    mic_c, far_c = (torch.complex(raw[name][..., 0], raw[name][..., 1])
                    for name in ('mic', 'far'))

    state = {name: np.zeros(inputs[name], dtype=np.float32)
             for name in handoff}
    cells = model.create_stream_state()
    packed, stream_taps, stream_enh = [], [], []
    with torch.no_grad():
        offline = model(mic_c, far_c)
        for t in range(mic_c.shape[1]):
            frame = tuple(raw[name][:, t:t + 1] for name in ('mic', 'far'))
            feed = dict(zip(signals, (value.numpy() for value in
                                      host_signal_inputs(MODEL, model,
                                                         frame))), **state)
            got = dict(zip(outputs, session.run(outputs, feed)))
            state = {name: got[out] for name, out in handoff.items()}
            packed.append(got[head])
            step = model.forward_stream(mic_c[:, t:t + 1], far_c[:, t:t + 1],
                                        cells)
            stream_taps.append(step.auxiliary['ccm_taps'])
            stream_enh.append(step.enhanced)
    stream_taps = torch.cat(stream_taps, dim=1)
    # The head packs each tap's real and imaginary parts last.
    planes = torch.from_numpy(np.concatenate(packed, axis=1)).reshape(
        stream_taps.shape + (2,))
    graph_taps = torch.complex(planes[..., 0], planes[..., 1])
    graph_enh = apply_causal_tf_filter(mic_c, graph_taps, model.time_order,
                                       model.freq_radius)
    off_taps = offline.auxiliary['ccm_taps']
    # An enhanced frame reads the microphone frames of its time taps.
    window = torch.cumsum(_energy(mic_c), 0)
    window = window - torch.cat((window.new_zeros(model.time_order),
                                 window[:-model.time_order]))
    return {
        'frames': mic_c.shape[1],
        'same_checkpoint': meta.get('checkpoint_sha256')
        == file_sha256(checkpoint),
        'depths': (int(meta['max_delay_frames']),
                   int(meta.get('checkpoint_max_delay_frames',
                                meta['max_delay_frames']))),
        'rows': {
            'A_taps': _row('(A) training vs streaming forward, taps',
                           off_taps, stream_taps, _energy(off_taps)),
            'A_enhanced': _row('(A) training vs streaming forward, enhanced',
                               offline.enhanced, torch.cat(stream_enh, 1),
                               window),
            'B_taps': _row('(B) streaming forward vs graph (FP32), taps',
                           stream_taps, graph_taps, _energy(stream_taps)),
            'C_enhanced': _row('(C) training forward vs graph + host CCM, '
                               'enhanced', offline.enhanced, graph_enh,
                               window),
        }}


def within_rounding(result):
    return all(max(row['whole_db'], row['worst_db']) < ROUNDING_DB
               for row in result['rows'].values())


def print_report(result, mic):
    print('%d frames of %s' % (result['frames'], mic))
    if not result['same_checkpoint']:
        print('note: the graph was exported from another checkpoint file')
    graph_depth, trained_depth = result['depths']
    if graph_depth != trained_depth:
        print('note: the graph searches %d delay frames, the checkpoint was '
              'trained with %d; both sides here use %d' % (
                  graph_depth, trained_depth, graph_depth))
    for row in result['rows'].values():
        print('%-50s max abs %.3g, whole %.1f dB, worst frame %d %.1f dB'
              % (row['label'], row['max_abs'], row['whole_db'],
                 row['worst_frame'], row['worst_db']))
    print('dB: relative to the taps, or to the microphone frames an '
          'enhanced frame reads; float rounding stays below %g dB: %s'
          % (ROUNDING_DB, 'within it' if within_rounding(result)
             else 'NOT within it'))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--mic', required=True)
    parser.add_argument('--far', required=True)
    parser.add_argument('--frames', type=int, default=DEFAULT_FRAMES,
                        help='the first N frames (default %(default)s; the '
                             'training forward holds every frame\'s delay '
                             'stacks at once, so memory grows with N)')
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error('--frames must be at least 1')
    result = compare(args.checkpoint, args.onnx, args.mic, args.far,
                     args.frames)
    print_report(result, args.mic)
    return 0 if within_rounding(result) else 1


if __name__ == '__main__':
    sys.exit(main())
