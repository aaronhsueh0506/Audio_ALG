#!/usr/bin/env python3
"""Internal calibration backend used by each model's ``inference.py``.

NumPy archive::

    python3 AIAEC/Align_ULCNet/inference.py calib \
        --checkpoint checkpoint.pth \
        --primary-dir calibration/linear_error \
        --far-dir calibration/raw_far \
        --frames 8192 --max-delay-frames 8 \
        --output AIAEC/Align_ULCNet/calib/align_ulcnet_d8.npz

Per-frame, per-input raw binary files::

    python3 AIAEC/Align_ULCNet/inference.py calib \
        --checkpoint checkpoint.pth \
        --primary-dir calibration/linear_error \
        --far-dir calibration/raw_far \
        --frames 8192 --max-delay-frames 8 \
        --format bin \
        --output AIAEC/Align_ULCNet/calib/align_ulcnet_d8

Align-ULCNet may instead take RAW microphone WAVs: pass ``--primary-is-mic``
and the checkpoint-matched frozen PBFDKF derives the linear-error stems
in-process, persisting them beside the artifact (``<output>_linear_error/``).
Without it, ``--primary-dir`` must hold stems stamped with the checkpoint's own
linear-AEC contract (that directory's ``linear_error.contract.json``, or a
``linear_error.done.json`` corpus ledger beside it); an unstamped, retired or
mismatching directory is refused before anything is written, unless
``--allow-unstamped-linear-error`` is given for the unstamped case (the report
records the override as ``linear_error_stamp``). The Align-ULCNet report and
manifest are stamped with the checkpoint's ``linear_aec_contract_version``,
``aec_behavior_hash``, ``linear_aec_contract_hash`` and ``error_input_seam``;
``PTQ/calib_analyze.py`` refuses an artifact whose stamp is missing, from
another contract version, or retired. ``--primary-is-mic`` stamps itself: the
derived directory gets its ``linear_error.contract.json`` from the same
checkpoint contract.

Align-ULCNet only: ``--events PATH`` replays per-hop alignment events
(Align_ULCNet/alignment_events.py) into the capture. PATH is a record file (one
primary/far pair) or a directory holding ``<relative wav name without
.wav>.events.json|csv|npz`` per pair. At ``--frames-per-call N > 1`` the packet's
``frame_reset`` control carries 1.0 on an event hop (0.0 otherwise; binary, never
quantized). At N = 1 the graph has no control input: an event hop resets the
state and is never captured (it is a bypass the accelerator does not run), and
is not counted in ``--frames``. Without ``--events`` every control is 0 and only
whole packets are captured; with it a short last packet is kept, zero-completed, and
its padding slots carry frame_reset 0.

``--skip-edges SEC`` runs each recording's first SEC seconds without capturing
them and stops SEC seconds before its end; the report records where each
recording's frames start (``source_starts``), since its first state is no
longer zero.

Every calibration run also exports and parity-checks the ONNX graph the
tensors bind to (default ``<output>.onnx``, override with ``--onnx``).

Binary output uses one directory per ONNX input and one file per invocation,
for example ``h_gru/h_gru_0000.bin``.  ``manifest.json`` records each
frame shape, dtype, byte order, D and state contract.  The output directory
must not already exist, preventing stale files from an older capture.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import warnings

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
_AINR_DIR = os.path.join(_REPO_ROOT, 'AINR')  # home of calibration_io
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _AINR_DIR not in sys.path:
    sys.path.insert(0, _AINR_DIR)

from calibration_io import (  # noqa: E402
    CALIBRATION_FORMATS,
    CalibrationFrames,
    add_selection_arguments,
    calibration_output,
    check_selection_arguments,
    sibling_onnx_path,
)

from AIAEC._calibration_common import (
    discover_pairs,
    far_mode_provenance,
    iter_blocks,
)
from AIAEC._export_common import (
    ALL_MODEL_NAMES,
    alignment_depth,
    load_checkpoint_model,
    set_alignment_depth,
)
from AIAEC._cli_common import ready_models_text, require_frames_per_call
from AIAEC._streaming_export import (
    GraphSplit,
    _build,
    host_signal_inputs,
    export_graph,
    requires_contiguous_calibration,
    state_precision_policy,
)
from AIAEC.Align_ULCNet.alignment_events import (
    EVENTS_HELP,
    EVENTS_SCHEMA,
    find_events_file,
)
from AIAEC.Align_ULCNet.inference import load_model as load_ulcnet_model
from AIAEC.dataset_gen.linear_aec import (
    LINEAR_AEC_CONTRACT_VERSION,
    RETIRED_BEHAVIOR_HASHES,
    LinearAecContract,
    require_linear_aec_contract,
)
from AIAEC.dataset_gen.linear_error_ledger import (
    claimed_vs_present,
    ledger_path,
    recorded_contract,
    recorded_identity,
)
from AIAEC.dataset_gen.seq_layout import scan_chunks
from AIAEC.Align_ULCNet.export_onnx import (
    ERROR_INPUT_SEAM as ULCNET_ERROR_INPUT_SEAM,
    export_graph as ulcnet_export_graph,
    graph_signals as ulcnet_graph_signals,
    next_state as ulcnet_next_state,
    packet_frame_reset as ulcnet_packet_frame_reset,
)


# Unlike the exporters, this recorder serves every candidate: Align-ULCNet's
# own graph is driven through its exporter's helpers below.


def input_range_report(arrays, policy):
    """Per-tensor calibration ranges, minus the tensors PTQ must not touch.

    A tensor named in ``state_precision_policy`` carries its policy marker
    instead of a range: the range of an undecayed accumulator depends on how
    long the capture ran, and percentiles over the int64 frame counter describe
    nothing, yet a quantizer reading the ``inputs`` block could not know to
    skip them.
    """
    report = {}
    for name, value in arrays.items():
        entry = {'shape': list(value.shape), 'dtype': str(value.dtype)}
        if name in policy:
            entry['precision'] = policy[name]
        else:
            entry.update({
                'min': float(value.min()),
                'max': float(value.max()),
                'p001': float(np.percentile(value, 0.1)),
                'p999': float(np.percentile(value, 99.9)),
            })
        report[name] = entry
    return report


LINEAR_ERROR_SIDECAR = 'linear_error.contract.json'
LINEAR_ERROR_SIDECAR_SCHEMA = 'aiaec-linear-error-stems-v1'


def linear_error_sidecar(linear_contract):
    """Self-description of a derived linear-error directory.

    ``linear_contract`` is the checkpoint's recorded linear-AEC contract dict.
    The sidecar repeats it with its fingerprint, the front-end contract version
    and the AEC behaviour hash, plus the seam the stems were taken from, so a
    later run that reuses the directory as ``--primary-dir`` can check the stems
    against its own checkpoint instead of trusting the directory name.
    """
    contract = LinearAecContract.from_dict(linear_contract)
    return {
        'schema': LINEAR_ERROR_SIDECAR_SCHEMA,
        'linear_aec_contract_version': contract.version,
        'aec_behavior_hash': contract.aec_behavior_hash,
        'linear_aec_contract_hash': contract.fingerprint(),
        'error_input_seam': ULCNET_ERROR_INPUT_SEAM,
        'sample_rate': contract.sample_rate,
        'linear_aec': contract.as_dict(),
    }


def _contract_from(recorded, path):
    """``LinearAecContract.from_dict`` with the stamp file named in the error
    (it refuses retired versions and malformed contracts)."""
    try:
        return LinearAecContract.from_dict(recorded)
    except ValueError as error:
        raise ValueError('%s: %s' % (path, error)) from error


def _stamp_from_sidecar(path):
    """The linear-AEC contract a derived-stems sidecar vouches for."""
    try:
        with open(path, 'r', encoding='utf-8') as stream:
            data = json.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError('%s does not read as JSON (%s)' % (path, error))
    if (not isinstance(data, dict)
            or data.get('schema') != LINEAR_ERROR_SIDECAR_SCHEMA
            or not isinstance(data.get('linear_aec'), dict)):
        raise ValueError('%s is not a %s sidecar' % (
            path, LINEAR_ERROR_SIDECAR_SCHEMA))
    stamp = _contract_from(data['linear_aec'], path)
    if data.get('linear_aec_contract_hash') != stamp.fingerprint():
        raise ValueError(
            '%s is internally inconsistent: its linear_aec contract '
            'fingerprints to %s, the file claims %s; it was edited or merged '
            'from two runs' % (path, stamp.fingerprint()[:12],
                               str(data.get('linear_aec_contract_hash'))[:12]))
    if data.get('error_input_seam') != ULCNET_ERROR_INPUT_SEAM:
        raise ValueError(
            '%s was taken from seam %r, the graph consumes %r' % (
                path, data.get('error_input_seam'), ULCNET_ERROR_INPUT_SEAM))
    return stamp


def _stamp_from_ledger(root):
    """The contract a corpus ledger beside ``root`` records, or ``None``.

    ``None`` covers no ledger and a fingerprint-only one without a recorded
    identity: the fingerprint alone cannot say which front end wrote the data.
    A ledger that
    does not name every chunk sequence present is a corpus mid-rematerialization
    (part old front end, part new) and is refused.
    """
    identity = recorded_identity(root)
    if identity is None:
        return None
    path = ledger_path(root)
    recorded = recorded_contract(root)
    stamp = _contract_from(identity, path)
    if stamp.fingerprint() != recorded:
        raise ValueError(
            '%s is internally inconsistent: the contract it records '
            'fingerprints to %s, the ledger claims %s' % (
                path, stamp.fingerprint()[:12], str(recorded)[:12]))
    _, missing, _ = claimed_vs_present(root, recorded, scan_chunks(root))
    if missing:
        raise ValueError(
            '%s does not claim %d of the chunk sequence(s) under %s (first: '
            '%06d): the corpus is part new front end and part old' % (
                path, len(missing), root, missing[0]))
    return stamp


def linear_error_provenance(primary_dir, linear_contract,
                            allow_unstamped=False):
    """Refuse pre-made linear-error stems from another front end than the model's.

    ``--primary-dir`` is taken as-is by the default Align-ULCNet path, so a
    directory written before the analysis-seam front end would calibrate
    silently. The stems must be stamped, by the sidecar of a derived
    directory or by a corpus ledger recording its contract, and the stamp must
    be the checkpoint's own linear-AEC contract (``linear_contract``) and not a
    retired version or behaviour hash. A matching retired stamp is refused too:
    the checkpoint check alone would let both sides agree on the old front end.

    No stamp refuses, unless ``allow_unstamped`` is set; that is recorded as
    such in the report. Returns the provenance dict the report carries.
    """
    root = os.path.abspath(primary_dir)
    sidecar = os.path.join(root, LINEAR_ERROR_SIDECAR)
    if os.path.isfile(sidecar):
        origin, path, stamp = 'sidecar', sidecar, _stamp_from_sidecar(sidecar)
    else:
        origin, path = 'corpus_ledger', ledger_path(root)
        stamp = _stamp_from_ledger(root)
    if stamp is None:
        if not allow_unstamped:
            raise ValueError(
                'linear-error stems in %s carry no front-end stamp (no %s, '
                'and no corpus ledger recording its contract at %s), so '
                'nothing says which linear-AEC front end wrote them. Derive '
                'them with --primary-is-mic from raw microphone WAVs, or '
                'pass --allow-unstamped-linear-error if you vouch for the '
                'data.' % (root, LINEAR_ERROR_SIDECAR, ledger_path(root)))
        warnings.warn(
            'calibrating on unstamped linear-error stems from %s; their '
            'front end is not verified against the checkpoint' % root,
            RuntimeWarning, stacklevel=2)
        return {'origin': 'unstamped_override', 'path': None}
    if stamp.aec_behavior_hash in RETIRED_BEHAVIOR_HASHES:
        raise ValueError(
            '%s records AEC behaviour %s, which is retired: it produced a '
            'different linear_error from this build (%s). These stems must '
            'not be calibrated on; recompute them with --primary-is-mic or '
            'rematerialize the corpus.' % (
                path, stamp.aec_behavior_hash, LINEAR_AEC_CONTRACT_VERSION))
    # The recorded side is the stamp, as for a corpus ledger at pack time.
    require_linear_aec_contract(
        linear_contract, stamp.as_dict(),
        'linear-error stems in %s (%s, expected) against the checkpoint '
        '(got)' % (root, origin))
    return {
        'origin': origin,
        'path': path,
        'linear_aec_contract_version': stamp.version,
        'aec_behavior_hash': stamp.aec_behavior_hash,
    }


def _materialize_linear_error(pairs, linear_contract, grid, output_path):
    """Derive linear-error stems from RAW microphone pairs, persistently.

    Runs the checkpoint-matched frozen PBFDKF (the exact engine deployment
    runs in C) hop by hop over every pair and writes the error stems beside
    the calibration artifact, so the recorded tensors stay auditable and the
    derived stems are reusable; ``linear_error.contract.json`` there records
    which contract produced them. Returns the pair list rewritten to use the
    derived stems as primary, plus the directory they were written to.
    """
    import soundfile as sf

    from AIAEC.inference_common import load_mic_far
    from AIAEC.training_common import LinearAecEngine

    root = str(output_path) + '_linear_error'
    derived = []
    for relative, primary_path, far_path in pairs:
        mic, far, _rates = load_mic_far(primary_path, far_path, grid.sr)
        engine = LinearAecEngine(n_lanes=1, sample_rate=grid.sr,
                                 contract=linear_contract)
        hops = []
        length = mic.shape[-1]
        for start in range(0, length, grid.hop_len):
            stop = min(start + grid.hop_len, length)
            error_hop, _ = engine(mic[:, start:stop], far[:, start:stop],
                                  grid.sr)
            hops.append(error_hop)
        error = torch.cat(hops, dim=-1)[:, :length]
        out_path = os.path.join(root, relative)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        sf.write(out_path, error.squeeze(0).cpu().numpy(), grid.sr,
                 subtype='FLOAT')
        derived.append((relative, out_path, far_path))
    # Written last: a run that stopped part-way leaves stems without a sidecar,
    # never a sidecar that vouches for an incomplete set.
    with open(os.path.join(root, LINEAR_ERROR_SIDECAR), 'w',
              encoding='utf-8') as stream:
        json.dump(linear_error_sidecar(linear_contract), stream, indent=2,
                  sort_keys=True)
        stream.write('\n')
    return derived, root


def _clip_events(args, relative, primary_path, grid):
    """The replayed events of one calibration clip, checked against its length."""
    from AIAEC.Align_ULCNet.alignment_events import AlignmentEvents
    from AIAEC.inference_common import load_linear_error_far

    path = (find_events_file(args.events, relative)
            if os.path.isdir(args.events) else args.events)
    events = AlignmentEvents.load(path)
    # Length at the model rate, as blocks_from_pair sees it (primary is the
    # linear-error stem; --primary-is-mic derives it at the same length).
    samples = load_linear_error_far(str(primary_path), None,
                                    grid.sr)[0].shape[-1]
    events.require_hops(samples, grid.hop_len)
    return events


def main(model_name: str) -> None:
    """Run one model's calib CLI; each model's inference.py names itself."""
    if model_name not in ALL_MODEL_NAMES:
        raise ValueError('unsupported AIAEC model: %s' % model_name)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--primary-dir', required=True)
    parser.add_argument('--far-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--format', choices=CALIBRATION_FORMATS, default=None,
                        help='bin or npz; inferred from --output when omitted')
    parser.add_argument('--frames', type=int, default=None,
                        help='number of streaming invocations to capture '
                             '(default 256; not with --select, which scans '
                             'every recording)')
    parser.add_argument('--max-delay-frames', type=int, default=None)
    parser.add_argument('--frames-per-call', type=int, default=1, metavar='N',
                        help='STFT frames per streaming invocation (default 1): '
                             'the graph and every captured tensor carry N time '
                             'frames, --frames still counts invocations. Only '
                             '%s support N > 1' % ready_models_text())
    parser.add_argument('--skip-edges', type=float, default=0.0,
                        metavar='SEC',
                        help='leave out the frames within SEC seconds of each '
                             'recording\'s start and end (default 0): the '
                             'stream still runs through them, but they are '
                             'not captured')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--events', default=None, metavar='PATH',
                        help='Align_ULCNet only: ' + EVENTS_HELP)
    parser.add_argument('--onnx', default=None,
                        help='where to write the graph these tensors bind to '
                             '(default: <output>.onnx)')
    parser.add_argument('--pair-replace', default=None,
                        metavar='PRIMARY_TOKEN:FAR_TOKEN',
                        help='pair mic_001.wav with lpb_001.wav by replacing '
                             'the token in primary names when looking up the '
                             'far tree (identical names still match first)')
    parser.add_argument('--primary-is-mic', action='store_true',
                        help='Align_ULCNet only: --primary-dir holds RAW '
                             'microphone WAVs; the checkpoint-matched frozen '
                             'PBFDKF derives the linear-error stems here and '
                             'persists them beside the artifact')
    parser.add_argument('--allow-unstamped-linear-error', action='store_true',
                        help='Align_ULCNet only: calibrate on --primary-dir '
                             'linear-error WAVs that carry no front-end '
                             'stamp (no linear_error.contract.json, no '
                             'corpus ledger). Without it such a directory is '
                             'refused; the report records the override')
    add_selection_arguments(parser)
    args = parser.parse_args()
    args.model_name = model_name
    check_selection_arguments(parser, args)
    if args.select is not None and requires_contiguous_calibration(model_name):
        parser.error('%s needs one uninterrupted stream; --select picks frames '
                     'from many' % model_name)
    if not (math.isfinite(args.skip_edges) and args.skip_edges >= 0):
        parser.error('--skip-edges must be 0 or more seconds')
    if args.skip_edges and requires_contiguous_calibration(model_name):
        parser.error('%s needs one uninterrupted stream from a fresh state; '
                     '--skip-edges leaves its start out' % model_name)
    if args.skip_edges and args.events and args.frames_per_call == 1:
        parser.error('--skip-edges records one start per recording; at '
                     '--frames-per-call 1 an --events hop restarts the state '
                     'inside one')
    if args.events and args.jobs > 1:
        parser.error('--events counts the replayed events in one process; '
                     'leave out --jobs')
    try:
        args.output, artifact_format = calibration_output(
            args.output, args.format, (args.onnx, args.report))
        require_frames_per_call(args.model_name, args.frames_per_call)
    except ValueError as error:
        parser.error(str(error))
    if (args.primary_is_mic and args.jobs > 1
            and os.path.exists(args.output + '_linear_error')):
        # The --jobs processes list that directory: stems left there by an
        # earlier run would join this one.
        parser.error('%s_linear_error exists; move it away or leave out '
                     '--jobs' % args.output)

    if args.primary_is_mic and args.model_name != 'Align_ULCNet':
        parser.error('--primary-is-mic applies only to Align_ULCNet; the '
                     'end-to-end models take microphone WAVs natively')
    if args.allow_unstamped_linear_error and (
            args.primary_is_mic or args.model_name != 'Align_ULCNet'):
        parser.error('--allow-unstamped-linear-error applies only to '
                     'Align_ULCNet --primary-dir linear-error WAVs, not to '
                     '--primary-is-mic or the microphone-input models')

    if args.events and args.model_name != 'Align_ULCNet':
        parser.error('--events applies only to Align_ULCNet')

    # Pairs are discovered before the model load and export, so a bad
    # --primary-dir/--far-dir fails on its own actionable error first.
    pair_replace = None
    if args.pair_replace:
        pieces = args.pair_replace.split(':')
        if len(pieces) != 2 or not pieces[0]:
            parser.error('--pair-replace takes PRIMARY_TOKEN:FAR_TOKEN')
        pair_replace = (pieces[0], pieces[1])
    pairs = discover_pairs(args.primary_dir, args.far_dir, pair_replace)
    random.Random(args.seed).shuffle(pairs)
    if args.events:
        if os.path.isfile(args.events) and len(pairs) != 1:
            parser.error('--events names one record file but %d primary/far '
                         'pairs were found; pass a directory of '
                         '<name>.events.json|csv|npz records' % len(pairs))
        if not os.path.exists(args.events):
            parser.error('--events path does not exist: %s' % args.events)

    # The graph is exported (and parity-checked) in the same process, from
    # the same wrapper the tensors below are recorded against, so the two
    # deployment artifacts cannot drift apart.
    onnx_path = sibling_onnx_path(args.output, args.onnx)
    frontend_stamp = {}
    linear_error_stamp = None
    rewrite, drop = {}, ()
    if args.model_name == 'Align_ULCNet':
        model, grid, linear_contract = load_ulcnet_model(
            args.checkpoint, 'cpu',
            max_delay_frames=args.max_delay_frames,
        )
        # Before the export writes anything: stems from another front end
        # must not reach the capture, and a refusal leaves no artifact.
        linear_error_stamp = (
            {'origin': 'derived_in_process', 'path': None}
            if args.primary_is_mic else linear_error_provenance(
                args.primary_dir, linear_contract,
                args.allow_unstamped_linear_error))
        wrapper, dummy, graph_metadata = ulcnet_export_graph(
            model, args.checkpoint, onnx_path, verify=True,
            frames_per_call=args.frames_per_call,
        )
        # The one-frame graph and the packet graph differ in input names (the
        # packet graph adds the frame_reset control), so both come off the
        # wrapper that was just exported.
        input_names = wrapper.input_names
        # One head plus full next-state; the state slots are taken from
        # next_state() rather than sliced, so only signal_inputs is read.
        split = GraphSplit(
            signal_inputs=wrapper.signal_inputs, head_outputs=1
        )
        state_layout_version = graph_metadata['state_layout_version']
        # Which linear-AEC front end produced the error tensors these ranges
        # describe: the checkpoint's own contract, the same fields the graph
        # sidecar carries. Only Align-ULCNet consumes a linear error; the
        # end-to-end models take the raw microphone and carry no stamp.
        frontend_stamp = {
            'linear_aec_contract_version': linear_contract['version'],
            'aec_behavior_hash': linear_contract['aec_behavior_hash'],
            'linear_aec_contract_hash': LinearAecContract.from_dict(
                linear_contract).fingerprint(),
            'error_input_seam': ULCNET_ERROR_INPUT_SEAM,
        }

        # The block carries RAW error/far RI; graph_signals applies the host
        # front end. State is rebuilt by next_state() rather than sliced.
        def make_signal(block, control):
            signals = ulcnet_graph_signals(
                model,
                torch.from_numpy(block['error']).unsqueeze(0),
                torch.from_numpy(block['far']).unsqueeze(0),
            )
            if args.frames_per_call != 1:
                # The packet's frame_reset: the replayed events of its frames
                # (all 0 without --events), exact 0.0 / 1.0 values.
                signals = signals + (ulcnet_packet_frame_reset(
                    control, args.frames_per_call),)
            return signals

        def advance_state(state, outputs):
            return ulcnet_next_state(outputs)

        if args.primary_is_mic and args.shard is None:
            pairs, derived = _materialize_linear_error(
                pairs, linear_contract, grid, args.output
            )
            # The --jobs processes read the stems derived here.
            rewrite['--primary-dir'] = derived
            drop = ('--primary-is-mic',)
    else:
        model, grid = load_checkpoint_model(args.model_name, args.checkpoint)
        checkpoint_depth = alignment_depth(model)
        if args.max_delay_frames is not None:
            set_alignment_depth(model, args.max_delay_frames)
        model.eval()
        built = _build(args.model_name, model, args.frames_per_call)
        graph_metadata = export_graph(grid, built, args.checkpoint, onnx_path,
                                      checkpoint_depth, verify=True,
                                      frames_per_call=args.frames_per_call)
        wrapper, dummy, input_names, _output_names, split = built
        signal_names = input_names[:split.signal_inputs]
        state_layout_version = graph_metadata.get('state_layout_version')

        def make_signal(block, control):
            return host_signal_inputs(args.model_name, model, tuple(
                torch.from_numpy(block[name]).unsqueeze(0)
                for name in signal_names
            ))

        def advance_state(state, outputs):
            return tuple(outputs[split.head_outputs:])
    feature_config = None

    policy = dict(state_precision_policy(args.model_name))
    if args.model_name == 'Align_ULCNet' and args.frames_per_call != 1:
        # A 0/1 control input is not an activation: no range, no integer PTQ.
        policy['frame_reset'] = 'binary_control_no_ptq'
    state_inputs = list(input_names[split.signal_inputs:])
    frames = CalibrationFrames(
        args, input_names, onnx_path,
        {'model_family': args.model_name,
         'checkpoint_sha256': graph_metadata['checkpoint_sha256'],
         'state_precision_policy': policy,
         'state_inputs': state_inputs},
        command=[sys.executable, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), args.model_name,
            'inference.py'), 'calib'],
        argv=sys.argv[1:], rewrite=rewrite, drop=drop)
    source_files = []
    source_starts = []
    event_frames = 0
    # Frames left out at each end of a recording.
    edge = math.ceil(round(args.skip_edges * grid.frame_rate, 6))
    with torch.no_grad():
        for relative, primary_path, far_path in frames.sources(pairs):
            # With --events the short last packet is kept and zero-completed
            # (its padding slots carry frame_reset 0); without it only whole
            # packets are captured, as before.
            blocks = list(iter_blocks(
                args.model_name,
                model,
                grid,
                primary_path,
                far_path,
                args.frames_per_call,
                feature_config,
                pad_tail=bool(args.events),
            ))
            if not blocks:
                continue
            if (requires_contiguous_calibration(args.model_name)
                    and len(blocks) < args.frames):
                continue
            state = tuple(
                value.clone() for value in dummy[split.signal_inputs:]
            )
            clip_events = None
            if args.events:
                clip_events = _clip_events(args, relative, primary_path,
                                           grid)
            start = len(frames)
            total = sum(real for _, real in blocks)
            for block_index, (block, real) in enumerate(blocks):
                if clip_events is None:
                    control = [0] * args.frames_per_call
                else:
                    # Slots past ``real`` (tail padding) are never events.
                    control = clip_events.packet_control(
                        block_index * args.frames_per_call,
                        real, args.frames_per_call)
                    event_frames += sum(control)
                if args.frames_per_call == 1 and control[0]:
                    # N = 1 boundary: no control input. The event hop is a
                    # bypass the accelerator never runs; the state restarts.
                    state = tuple(
                        value.clone() for value in dummy[split.signal_inputs:]
                    )
                    continue
                first = block_index * args.frames_per_call
                if first + real > total - edge:
                    break
                inputs = make_signal(block, control) + state
                if first >= edge:
                    frames.add(inputs)
                outputs = wrapper(*inputs)
                state = advance_state(state, outputs)
                if frames.full(args.frames):
                    break
            if len(frames) > start:
                source_files.append(relative)
                source_starts.append(start)
            if frames.full(args.frames):
                break
    if frames.empty() and requires_contiguous_calibration(args.model_name):
        raise RuntimeError(
            '%s calibration requires one uninterrupted source with at least '
            '%d frames; cumulative state ranges must not be assembled from '
            'state-reset clips' % (args.model_name, args.frames)
        )
    if frames.empty():
        raise RuntimeError('no calibration frames were produced')

    # The frames written: every one captured, or the --select choice.
    report = frames.write(
        args.output, artifact_format,
        lambda arrays: _calibration_report(
            args, arrays, policy, graph_metadata, onnx_path, grid, model,
            linear_error_stamp, state_layout_version, source_files,
            frontend_stamp, event_frames, state_inputs, source_starts),
        limit=args.frames, source_names=[relative for relative, _, _ in pairs])
    print('%s: %d streaming frames, graph %s' %
          (args.output, report['frames'], onnx_path))


def _calibration_report(args, arrays, policy, graph_metadata, onnx_path, grid,
                        model, linear_error_stamp, state_layout_version,
                        source_files, frontend_stamp, event_frames,
                        state_inputs, source_starts):
    report = {
        'schema': 'aiaec-stateless-stream-calibration-v1',
        'model_family': args.model_name,
        'checkpoint_sha256': graph_metadata['checkpoint_sha256'],
        'graph': os.path.basename(onnx_path),
        'sample_rate': int(grid.sr),
        'n_fft': int(grid.n_fft),
        'win_len': int(grid.win_len),
        'hop_len': int(grid.hop_len),
        'input_feature_frames': args.frames_per_call,
        'primary_source': (
            'raw_mic_via_frozen_pbfdkf' if args.primary_is_mic
            else 'materialized_primary_wavs'),
        'derived_linear_error_dir': (
            os.path.basename(str(args.output)) + '_linear_error'
            if args.primary_is_mic else None),
        # Where the primary linear-error stems were vouched for (Align_ULCNet
        # only): the sidecar or corpus ledger that matched the checkpoint, the
        # in-process derivation, or an explicit unstamped override.
        'linear_error_stamp': linear_error_stamp,
        'calibration_far_input_mode': far_mode_provenance(
            args.model_name)[0],
        'deployment_far_input_mode': far_mode_provenance(
            args.model_name)[1],
        'max_delay_frames': alignment_depth(model),
        # The exported graph records the same field; a board that pairs a
        # calibration set with a graph compares the two before trusting the
        # ranges. Only models with a C boundary class are versioned.
        'state_layout_version': state_layout_version,
        'frames': int(next(iter(arrays.values())).shape[0]),
        'seed': args.seed,
        'source_files': source_files,
        'state_inputs': state_inputs,
        'state_precision_policy': policy,
        'contiguous_state_frames': (
            int(next(iter(arrays.values())).shape[0])
            if requires_contiguous_calibration(args.model_name) else None
        ),
        'inputs': input_range_report(arrays, policy),
        **frontend_stamp,
    }
    if args.frames_per_call != 1:
        report['frames_per_call'] = int(args.frames_per_call)
    if args.skip_edges:
        # The first state kept is not zero; a selection drops the starts.
        report['source_starts'] = source_starts
    if args.events:
        report['alignment_events'] = {
            'schema': EVENTS_SCHEMA,
            'source': os.path.abspath(args.events),
            'edge_rule': 'changed or (solid rising after an earlier hop)',
            # N > 1: frames of captured packets whose frame_reset is 1.0;
            # N = 1: event hops that restarted the state and were not captured.
            'event_frames_replayed': int(event_frames),
        }
    return report
