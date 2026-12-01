#!/usr/bin/env python3
r"""DeepVQE-S: does the exported graph compute the trained model (FP32)?

    python3 AIAEC/DeepVQE_S/check_export.py --checkpoint checkpoint.pth \
        --onnx calib/model.onnx --mic mic.wav --far far.wav [--calib calib/model]

One recording, framed as the board frames it, runs through the training
forward (whole sequence), the streaming forward and the exported graph under
ONNX Runtime (FP32, one frame per call, carrying its own state) followed by
the host's last conv (the weights exported with the graph) and CCM. Each
pair's difference is printed in dB; float rounding stays below about -100 dB,
and the exit status is 1 when a pair is above it.

With --calib, the graph's head is also rounded to a --bits min/max grid over
its range on that calibration artifact's frames, as a converter that keeps
only the head's own rounding would leave it, and the host's taps from it are
compared with the FP32 ones frame by frame (cosine and dB). That is a
measurement, not part of the exit status.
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
from AIAEC._streaming_export import (  # noqa: E402
    DeepVqeHostTail, host_signal_inputs, load_ccm_up_weights)
from AIAEC.aiaec_common import apply_causal_tf_filter  # noqa: E402

MODEL = 'DeepVQE_S'
ROUNDING_DB = -100.0
DEFAULT_FRAMES = 1000
WORST = 5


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


def _session(onnx_path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(onnx_path, options,
                                providers=['CPUExecutionProvider'])


def _ptq():
    """PTQ's calib_analyze and quant_sim (the --calib measurement only)."""
    ptq = os.path.join(_ROOT, 'PTQ')
    if ptq not in sys.path:
        sys.path.insert(0, ptq)
    import calib_analyze
    import quant_sim
    return calib_analyze, quant_sim


def head_range(session, onnx_path, artifact):
    """min and max of the graph's head over a calibration artifact's frames,
    each run with its recorded state: the range a min/max converter gives
    the head. The artifact must have been captured with this graph's
    checkpoint and layout (calib_analyze's pairing check, with the hash on
    both sides)."""
    calib_analyze, _ = _ptq()
    art = calib_analyze.load_artifact(artifact, graph=onnx_path)
    calib_analyze.check_pairing(art, onnx_path, require_hash=True)
    names = [value.name for value in session.get_inputs()]
    head = session.get_outputs()[0].name
    lo, hi = np.inf, -np.inf
    for k in range(art.frames):
        out = session.run([head], {name: art.arrays[name][k]
                                   for name in names})[0]
        lo, hi = min(lo, float(out.min())), max(hi, float(out.max()))
    return lo, hi


def _measure_quantised(packed, q_packed, rows, lo, hi, bits):
    """Per-frame cosine and RMS of the taps from the rounded head against
    the FP32 ones (quant_sim's rules), the lowest WORST frames, and the dB
    rows."""
    _, quant_sim = _ptq()
    per_frame = []
    for k in range(len(packed)):
        a = packed[k].double().numpy().ravel()
        na = float(a @ a)
        cos, err = quant_sim.compare(a, q_packed[k].numpy(), na)
        per_frame.append((k, cos, float(np.sqrt(na / a.size)), err))
    cosine = np.array([cos for _, cos, _, _ in per_frame])
    return dict(rows, bits=bits, range=(lo, hi),
                step=quant_sim.grid_levels(lo, hi, 'asym', bits)[0],
                cosine_median=float(np.median(cosine)),
                worst=[per_frame[k] for k in np.argsort(cosine)[:WORST]])


def compare(checkpoint, onnx_path, mic, far, frames=DEFAULT_FRAMES,
            calib=None, bits=16):
    session = _session(onnx_path)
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
    weights = load_ccm_up_weights(onnx_path, meta.get('host_weights'))
    rounded = None
    if calib is not None:
        calib_analyze, _ = _ptq()
        lo, hi = calib_analyze.grid_range(
            *head_range(session, onnx_path, calib), 'asym')
        rounded = []

    model, grid = load_checkpoint_model(MODEL, checkpoint)
    set_alignment_depth(model, int(meta['max_delay_frames']))
    model.eval()
    blocks = [block for block, _ in itertools.islice(
        iter_blocks(MODEL, model, grid, mic, far, 1), frames)]
    if not blocks:
        raise ValueError('%s gives no frame' % mic)
    raw = {name: torch.from_numpy(np.concatenate(
        [block[name] for block in blocks]))[None] for name in ('mic', 'far')}
    tail = DeepVqeHostTail(weights, grid.n_freqs)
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
            packed.append(tail.step(torch.from_numpy(got[head])))
            if rounded is not None:
                rounded.append(calib_analyze.quantize(got[head], lo, hi,
                                                      bits, 'asym'))
            step = model.forward_stream(mic_c[:, t:t + 1], far_c[:, t:t + 1],
                                        cells)
            stream_taps.append(step.auxiliary['ccm_taps'])
            stream_enh.append(step.enhanced)
    stream_taps = torch.cat(stream_taps, dim=1)

    def complex_taps(packed_taps):
        # The host's taps pack each tap's real and imaginary parts last.
        planes = torch.cat(packed_taps, dim=1).reshape(
            stream_taps.shape + (2,))
        return torch.complex(planes[..., 0], planes[..., 1])

    graph_taps = complex_taps(packed)
    graph_enh = apply_causal_tf_filter(mic_c, graph_taps, model.time_order,
                                       model.freq_radius)
    off_taps = offline.auxiliary['ccm_taps']
    # An enhanced frame reads the microphone frames of its time taps.
    window = torch.cumsum(_energy(mic_c), 0)
    window = window - torch.cat((window.new_zeros(model.time_order),
                                 window[:-model.time_order]))
    measured = None
    if rounded is not None:
        tail.reset()
        q_packed = [tail.step(torch.from_numpy(h)) for h in rounded]
        q_taps = complex_taps(q_packed)
        q_enh = apply_causal_tf_filter(mic_c, q_taps, model.time_order,
                                       model.freq_radius)
        measured = _measure_quantised(packed, q_packed, {
            'taps': _row('(D) taps from the %d-bit head vs FP32' % bits,
                         graph_taps, q_taps, _energy(graph_taps)),
            'enhanced': _row('(D) enhanced from the %d-bit head vs FP32'
                             % bits, graph_enh, q_enh, window)},
            lo, hi, bits)
    return {
        'quantised_head': measured,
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


def print_quantised(measured):
    if measured is None:
        return
    lo, hi = measured['range']
    print('head rounded to %d bits, asymmetric min/max over the calibration '
          'range %.6g .. %.6g, step %.3g (the board sample prints the head '
          'port\'s scale); the rest in float:'
          % (measured['bits'], lo, hi, measured['step']))
    for key in ('taps', 'enhanced'):
        row = measured[key]
        print('  %-48s whole %.1f dB, worst frame %d %.1f dB'
              % (row['label'], row['whole_db'], row['worst_frame'],
                 row['worst_db']))
    print('  taps cosine per frame: median %.6f; lowest:'
          % measured['cosine_median'])
    for k, cos, rms, err in measured['worst']:
        print('    frame %5d  cosine %.6f  taps RMS %.3g  error RMS %.3g'
              % (k, cos, rms, err))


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
    print_quantised(result['quantised_head'])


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
    parser.add_argument('--calib', default=None, metavar='ARTIFACT',
                        help='also round the head to --bits over its range '
                             'on this calibration artifact (captured with '
                             'the same graph) and compare the host\'s taps')
    parser.add_argument('--bits', type=int, default=16,
                        help='head width for --calib (default %(default)s)')
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error('--frames must be at least 1')
    if not 2 <= args.bits <= 16:
        parser.error('--bits must be 2 .. 16')
    result = compare(args.checkpoint, args.onnx, args.mic, args.far,
                     args.frames, args.calib, args.bits)
    print_report(result, args.mic)
    return 0 if within_rounding(result) else 1


if __name__ == '__main__':
    sys.exit(main())
