#!/usr/bin/env python3
r"""How much of a graph's float result min/max quantisation keeps, per tensor
and per frame.

    python3 PTQ/quant_sim.py calib/sel --onnx calib/model.onnx
    python3 PTQ/quant_sim.py calib/sel --against calib/bad.npz --trim 0.5

The calibration artifact is the one given to the converter. Every graph input
and every float tensor inside the graph takes the range of the values it
reaches over those frames, replayed through the float graph as the converter
does (``calib_analyze.py``'s replay).  Tensors joined by a Concat, Slice,
Split, Pad, Gather or a layout operator share one range, and a group holding
a recurrent-state input or output uses a symmetric grid, since those ports
need zero point 0 (``--no-share``: every tensor on its own grid).  The state
inputs and the outputs that continue them are the graph's ``state_handoff``
metadata (without it, each input with a ``<name>_out`` output).

The frames checked are the calibration frames themselves, numbered as the
artifact numbers them (a BIN file's index), or those of ``--against``.  Each
frame runs through the float graph and through a copy in which every one of
those tensors is quantised and dequantised on its grid before anything reads
it, once per width of ``--bits`` (default 8,16).  Per tensor and frame:

  own     cosine of the float tensor and the same tensor quantised on its
          grid: what this tensor's own grid loses (resolution, and clipping
          when the frame goes past the range);
  chain   cosine of the float tensor and the quantised copy's: what is lost
          from the inputs up to this tensor on this frame, the frame's
          recorded state inputs quantised too;
  rms     the float tensor's RMS on the frame;
  err     the RMS of the quantised copy's tensor minus the float one, in the
          tensor's units: the chain's loss as an amount (on a frame whose
          values are near zero the cosine drops while err stays small);
  steps   the frame's RMS over the grid step (how many steps its values span);
  clip    the share of its values outside the range.

When the checked frames are one stream per source (a capture without
``--select``: every recorded state input continues the float graph's state
output of the frame before), a second run carries the quantised copy's own
state from frame to frame, so the error that circulates through the
recurrent state is counted too (``stream``, with its own ``err``).

``--trim PCT`` repeats the check with each range set without the PCT % most
extreme calibration frames on each side (``--trim-only`` names the tensors to
trim) and prints the narrower ranges, to try with the converter's manual
ranges.

Not modelled: weights stay float, fused operators, table-based activations,
the gates inside a recurrent operator, and any rule of the converter beyond
the range sharing above.  When the converter's cosine of a layer on a frame
matches ``chain``, min/max grids explain it; when it matches the 8-bit column
of a 16-bit conversion, that node ran on 8 bits; when it is far below both,
the converter does something this model does not.  This tool is part of the
``calib_analyze.py`` family and uses its internals.
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import calib_analyze as ca  # noqa: E402

DEFAULT_BITS = (8, 16)
DEFAULT_BELOW = 0.99
TOP = 15
WORST_FRAMES = 5
PROGRESS_FRAMES = 1000
TRIM_SHOWN = 1e-3            # a trimmed range listed when it moves this much
# Operators that move values unchanged: their data inputs (every input of a
# Concat, the first of the others) and outputs share one scale.
SHARE_OPS = frozenset(('Concat', 'Slice', 'Split', 'Pad', 'Gather')) \
    | ca.UNFOLLOWED_OPS
SUFFIX = '__qsim'


# --------------------------------------------------------------------------
# Ranges
# --------------------------------------------------------------------------

class _Union:
    def __init__(self):
        self.parent = {}

    def find(self, name):
        self.parent.setdefault(name, name)
        while self.parent[name] != name:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def share_groups(graph, names):
    """name -> id of the group of ``names`` that share one scale."""
    union = _Union()
    for node in graph.node:
        if node.op_type not in SHARE_OPS or not node.output:
            continue
        data = node.input if node.op_type == 'Concat' else node.input[:1]
        for item in (*data, *node.output):
            if item:
                union.join(item, node.output[0])
    return {name: union.find(name) for name in names}


def grid_levels(lo, hi, kind, bits):
    """(step, lowest level, highest level) of the ``bits``-wide grid
    ``calib_analyze.quantize`` puts over [lo, hi] (from ``grid_range``): the
    values it can hold are level * step. All zero for an empty range."""
    if kind == 'asym':
        top = 2 ** bits - 1
        step = (hi - lo) / top
        if step <= 0:
            return 0.0, 0.0, 0.0
        # rint(x/s) + z clipped to 0..top, minus z: rint(x/s) clipped to
        # -z..top-z.
        point = float(np.clip(np.rint(-lo / step), 0, top))
        return step, -point, top - point
    top = 2 ** (bits - 1) - 1
    low = top if kind == 'sym' else top + 1
    step = hi / low
    return (step, -low, top) if step > 0 else (0.0, 0.0, 0.0)


class Ranges:
    """The grid of every quantised tensor: (lo, hi, scheme) after sharing;
    ``groups`` lists the members of each group."""

    def __init__(self, lo, hi, scheme, groups):
        self.lo, self.hi, self.scheme, self.groups = lo, hi, scheme, groups

    @classmethod
    def build(cls, frame_min, frame_max, port_groups, groups, base_scheme,
              trim=0.0, trim_only=None):
        """``frame_min`` / ``frame_max``: name -> per-calibration-frame
        extremes; ``groups``: name -> group id (a name missing is alone);
        ``port_groups``: the ids of the groups holding a state input or
        output; ``base_scheme``: name -> grid without sharing."""
        lo, hi = {}, {}
        for name in frame_min:
            if trim and (trim_only is None or name in trim_only):
                lo[name] = float(np.percentile(frame_min[name], trim))
                hi[name] = float(np.percentile(frame_max[name], 100 - trim))
            else:
                lo[name] = float(frame_min[name].min())
                hi[name] = float(frame_max[name].max())
        members = {}
        for name in frame_min:
            members.setdefault(groups.get(name, name), []).append(name)
        out_lo, out_hi, scheme = {}, {}, {}
        for gid, group in members.items():
            kinds = {base_scheme[name] for name in group}
            if gid in port_groups and 'asym' in kinds:
                kinds = (kinds - {'asym'}) | {'sym'}
            kind = 'pow2' if 'pow2' in kinds else (
                'sym' if 'sym' in kinds else 'asym')
            a, b = ca.grid_range(min(lo[name] for name in group),
                                 max(hi[name] for name in group), kind)
            for name in group:
                out_lo[name], out_hi[name], scheme[name] = (float(a), float(b),
                                                            kind)
        return cls(out_lo, out_hi, scheme, members)

    def levels(self, name, bits):
        return grid_levels(self.lo[name], self.hi[name], self.scheme[name],
                           bits)


# --------------------------------------------------------------------------
# The quantised copy of the graph
# --------------------------------------------------------------------------

def _fake_quant_nodes(name, out, levels, tag):
    """Nodes computing ``out`` = ``name`` quantised and dequantised on the
    grid of ``levels`` (``grid_levels``), and their constants."""
    from onnx import helper, numpy_helper

    def const(label, value):
        return numpy_helper.from_array(np.asarray(value, dtype=np.float32),
                                       '%s_%s%s' % (tag, label, SUFFIX))

    scale, low, high = levels
    if scale <= 0:
        zero = const('zero', 0.0)
        return [helper.make_node('Mul', [name, zero.name], [out])], [zero]
    consts = [const('scale', scale), const('low', low), const('high', high)]
    s, a, b = (c.name for c in consts)
    q, r, c = ('%s_%s%s' % (tag, part, SUFFIX) for part in ('q', 'r', 'c'))
    nodes = [helper.make_node('Div', [name, s], [q]),
             helper.make_node('Round', [q], [r]),
             helper.make_node('Clip', [r, a, b], [c]),
             helper.make_node('Mul', [c, s], [out])]
    return nodes, consts


def quantised_graph(model, ranges, quantised, bits):
    """A copy of ``model`` (an onnx ModelProto) in which every name of
    ``quantised`` (graph inputs and node outputs) is fake-quantised before
    any node reads it; the quantised value of ``name`` is the output
    ``name + SUFFIX``."""
    import onnx

    for node in model.graph.node:
        if any(attr.type in (onnx.AttributeProto.GRAPH,
                             onnx.AttributeProto.GRAPHS)
               for attr in node.attribute):
            raise ValueError('a graph with subgraphs (%s) is not supported'
                             % node.op_type)
    opset = max((item.version for item in model.opset_import
                 if item.domain in ('', 'ai.onnx')), default=0)
    if opset < 11:
        raise ValueError('the quantised copy needs opset 11 or later (Round, '
                         'Clip with min/max inputs); the graph has %d' % opset)
    position = {name: k for k, name in enumerate(quantised)}
    nodes, consts = [], []

    def add(name):
        made, values = _fake_quant_nodes(name, name + SUFFIX,
                                         ranges.levels(name, bits),
                                         'fq%d' % position[name])
        nodes.extend(made)
        consts.extend(values)

    inputs = {value.name for value in model.graph.input}
    for name in quantised:
        if name in inputs:
            add(name)
    for node in model.graph.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        for k, item in enumerate(copy.input):
            if item in position:
                copy.input[k] = item + SUFFIX
        nodes.append(copy)
        for item in node.output:
            if item in position:
                add(item)
    out = ca.with_outputs(model, [name + SUFFIX for name in quantised])
    del out.graph.node[:]
    out.graph.node.extend(nodes)
    out.graph.initializer.extend(consts)
    return out


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

def cosine(a, b, na):
    """Cosine of float64 ``a`` (``na`` = a·a) and ``b``; 1 when both are
    zero, 0 when one is."""
    b = np.asarray(b, dtype=np.float64).ravel()
    nb = float(b @ b)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(a.ravel() @ b / np.sqrt(na * nb))


def compare(a, b, na):
    """``cosine(a, b, na)`` and the RMS of ``b - a``."""
    b = np.asarray(b, dtype=np.float64).ravel()
    d = b - a.ravel()
    return cosine(a, b, na), float(np.sqrt(d @ d / d.size))


def calibration_extremes(cal, graph_path):
    """Per-frame minimum and maximum of every quantised input and every
    followed tensor over the calibration frames; the replay result."""
    replay = ca._Replay(graph_path, cal.specs, cal.report, False)
    for a in range(0, cal.frames, ca.BLOCK):
        z = min(a + ca.BLOCK, cal.frames)
        replay.run({name: value[a:z] for name, value in cal.arrays.items()},
                   z - a)
    layers = replay.finish()
    frame_min, frame_max = {}, {}
    for name in cal.names:
        flat = cal.arrays[name].reshape(cal.frames, -1)
        frame_min[name] = flat.min(axis=1).astype(np.float64)
        frame_max[name] = flat.max(axis=1).astype(np.float64)
    for col, name in enumerate(layers['names']):
        frame_min[name] = layers['frame_min'][:, col].astype(np.float64)
        frame_max[name] = layers['frame_max'][:, col].astype(np.float64)
    return frame_min, frame_max, layers


def state_pairs(model):
    """(state input, the graph output that continues it): the exporters'
    ``state_handoff`` metadata, else every input with a ``<name>_out``
    output."""
    props = {prop.key: prop.value for prop in model.metadata_props}
    if 'state_handoff' in props:
        return list(json.loads(props['state_handoff']).items())
    outputs = {value.name for value in model.graph.output}
    return [(name, name + '_out') for name, _, _ in ca._graph_inputs(model)
            if name + '_out' in outputs]


class Check:
    """One quantised copy (one width, one set of ranges) and its results."""

    def __init__(self, bits, ranges, trimmed, model, quantised, names, frames,
                 pairs, stream):
        self.bits, self.ranges, self.trimmed = bits, ranges, trimmed
        self.label = '%d-bit%s' % (bits, ' trimmed' if trimmed else '')
        self.key = '%dbit%s' % (bits, '_trimmed' if trimmed else '')
        self.session = ca.make_session(quantised_graph(model, ranges,
                                                       quantised, bits))
        self.names, self.pairs = names, pairs
        self.fetch = [name + SUFFIX for name in names]
        self.stream_fetch = self.fetch + [out for _, out in pairs]
        self.lo = [ranges.lo[name] for name in names]
        self.hi = [ranges.hi[name] for name in names]
        levels = [ranges.levels(name, bits) for name in names]
        self.step = np.array([step for step, _, _ in levels])
        # A value is clipped where rounding would pass the outer levels.
        self.limits = [((low - 0.5) * step, (high + 0.5) * step)
                       for step, low, high in levels]
        shape = (frames, len(names))
        self.own = np.ones(shape, dtype=np.float32)
        self.chain = np.ones(shape, dtype=np.float32)
        self.err = np.zeros(shape, dtype=np.float32)
        self.clip = np.zeros(shape, dtype=np.float32)
        self.stream = np.ones(shape, dtype=np.float32) if stream else None
        self.stream_err = np.zeros(shape, dtype=np.float32) if stream else None
        self.carry = None

    def measure(self, j, feed, values, norms):
        """``values``: the float tensors (float64) of the frame, ``norms``
        their squared norms."""
        got = self.session.run(self.fetch, feed)
        for col, value in enumerate(values):
            quantised = ca.quantize(value, self.lo[col], self.hi[col],
                                    self.bits,
                                    self.ranges.scheme[self.names[col]])
            self.own[j, col] = cosine(value, quantised, norms[col])
            self.chain[j, col], self.err[j, col] = compare(value, got[col],
                                                           norms[col])
            low, high = self.limits[col]
            self.clip[j, col] = np.count_nonzero(
                (value < low) | (value > high)) / value.size

    def measure_stream(self, j, feed, values, norms, start):
        """The frame with this copy's own state from the frame before (the
        recorded state at a source's first frame)."""
        if not start and self.carry is not None:
            feed = dict(feed, **self.carry)
        got = self.session.run(self.stream_fetch, feed)
        for col, value in enumerate(values):
            self.stream[j, col], self.stream_err[j, col] = compare(
                value, got[col], norms[col])
        self.carry = {name: value for (name, _), value in
                      zip(self.pairs, got[len(self.fetch):])}

    def steps(self, rms):
        """The RMS of each frame and tensor in grid steps."""
        with np.errstate(divide='ignore'):
            return np.where(self.step > 0, rms / np.where(self.step > 0,
                                                          self.step, 1),
                            np.inf)


def _continues(feed, carry, pairs):
    """Whether the recorded state inputs of a frame are the float graph's
    state outputs of the frame before (to the capture's float precision)."""
    return all(np.array_equal(feed[name], carry[name])
               or np.allclose(feed[name], carry[name], rtol=1e-4, atol=1e-5)
               for name, _ in pairs)


def run(cal, target, graph_path, bits=DEFAULT_BITS, scheme='asym',
        share=True, trim=0.0, trim_only=None, frames=None, progress=None):
    """Measure the frames of ``target`` (``frames``: indices, default all)
    against ranges from ``cal``."""
    model = ca._load_graph(graph_path)
    feed_names = [name for name, _, _ in ca._graph_inputs(model)]
    frame_min, frame_max, layers = calibration_extremes(cal, graph_path)
    names = list(layers['names'])
    quantised = list(cal.names) + names
    if trim_only and trim_only - set(quantised):
        raise ValueError('--trim-only names no quantised tensor (a float '
                         'input or a tensor the replay follows): %s' % ', '.join(
                             sorted(trim_only - set(quantised))))
    pairs = state_pairs(model)
    state = [name for name, _ in pairs]
    ports = set(state) | {out for _, out in pairs}
    groups = (share_groups(model.graph, quantised + sorted(ports)) if share
              else {})
    port_groups = {groups.get(name, name) for name in ports}
    base = dict(ca._schemes(cal.names, set(state), scheme),
                **{name: ca.LAYER_SCHEME for name in names})

    def ranges(cut):
        return Ranges.build(frame_min, frame_max, port_groups, groups, base,
                            cut, trim_only)

    index = (np.arange(target.frames) if frames is None
             else np.asarray(frames, dtype=np.int64))
    starts = ca.segment_starts(target, state) if state else [0]
    reliable = (len(starts) == len(target.report.get('source_files') or [])
                and 'selection' not in target.report)
    sources = _frame_sources(target, index, starts, reliable)
    starts = set(starts)
    stream = frames is None and bool(pairs) and reliable
    float_session = ca.make_session(ca.with_outputs(model, names))
    first = float_session.run(names, {name: target.arrays[name][index[0]]
                                      for name in feed_names})
    odd = [name for name in cal.names
           if cal.arrays[name].dtype != np.float32] + [
        name for name, value in zip(names, first)
        if value.dtype != np.float32]
    if odd:
        raise ValueError('the quantised copy handles float32 tensors only: %s'
                         % ', '.join(odd[:5]))
    sets = [(False, ranges(0.0))] + ([(True, ranges(trim))] if trim else [])
    checks = [Check(b, grid, trimmed, model, quantised, names, len(index),
                    pairs, stream) for trimmed, grid in sets for b in bits]
    fetch = names + [out for _, out in pairs if out not in names]
    rms = np.zeros((len(index), len(names)), dtype=np.float32)
    broken = carry = None
    for j, frame in enumerate(index):
        feed = {name: target.arrays[name][frame] for name in feed_names}
        values = float_session.run(fetch, feed)
        layer = [value.astype(np.float64) for value in values[:len(names)]]
        norms = [float(value.ravel() @ value.ravel()) for value in layer]
        rms[j] = np.sqrt([n / value.size for n, value in zip(norms, layer)])
        start = int(frame) in starts
        if stream and broken is None and carry is not None and not start \
                and not _continues(feed, carry, pairs):
            broken = int(frame)
        by_name = dict(zip(fetch, values))
        carry = {name: by_name[out] for name, out in pairs}
        for check in checks:
            check.measure(j, feed, layer, norms)
            if stream and broken is None:
                check.measure_stream(j, feed, layer, norms, start)
        if progress and (j + 1) % PROGRESS_FRAMES == 0:
            progress(j + 1)
    if broken is not None:
        for check in checks:
            check.stream = check.stream_err = None
    heads = [_followed(model, value.name, set(names))
             for value in model.graph.output]
    return {'names': names, 'ops': list(layers['ops']),
            'inputs': list(cal.names), 'frames': index, 'sources': sources,
            'head': next((head for head in heads if head), names[-1]),
            'checks': checks, 'rms': rms, 'stream_broken': broken,
            'stateful': bool(pairs), 'trim_only': trim_only,
            'calibration_frames': cal.frames}


def _followed(model, name, names):
    """The followed tensor (of ``names``) a graph output repeats through
    layout operators, or None."""
    producer = {out: node for node in model.graph.node for out in node.output}
    while name not in names:
        node = producer.get(name)
        if node is None or node.op_type not in ca.UNFOLLOWED_OPS \
                or not node.input:
            return None
        name = node.input[0]
    return name


def _frame_sources(art, index, starts, reliable):
    """'frame source:local' per checked frame, or the frame number alone."""
    if not reliable:
        return [str(int(i)) for i in index]
    files = art.report['source_files']
    bounds = np.asarray(starts)
    out = []
    for frame in index:
        k = int(np.searchsorted(bounds, frame, side='right') - 1)
        out.append('%d %s:%d' % (int(frame), os.path.basename(files[k]),
                                 int(frame - bounds[k])))
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def print_report(result, below=DEFAULT_BELOW, top=TOP):
    names, ops, checks = result['names'], result['ops'], result['checks']
    head = result['head']
    col = names.index(head)
    print('ranges from %d calibration frames; %d frames checked'
          % (result['calibration_frames'], len(result['frames'])))
    shared = [members for members in checks[0].ranges.groups.values()
              if len(members) > 1]
    if shared:
        print('%d groups share one range, e.g. %s' % (
            len(shared), ', '.join(max(shared, key=len)[:6])))
    rms = result['rms']

    def per_frame(arrays, cuts, form):
        """One line per check; ``arrays(check)`` = (per-frame values, the
        stream run's or None)."""
        spec = ' / '.join([form] * len(cuts))
        for check in checks:
            values, stream = arrays(check)
            line = '  %-16s per frame ' % check.label + spec % tuple(
                np.percentile(values[:, col], cuts))
            if stream is not None:
                line += '   stream ' + spec % tuple(
                    np.percentile(stream[:, col], cuts))
            print(line)

    print()
    print('output %s, cosine per frame (min / 1st percentile / median):'
          % head)
    per_frame(lambda c: (c.chain, c.stream), (0, 1, 50), '%.5f')
    print('output %s, float RMS per frame (min / median / max): %.3g / %.3g '
          '/ %.3g' % ((head,) + tuple(np.percentile(rms[:, col],
                                                    (0, 50, 100)))))
    print('output %s, error RMS per frame (median / 99th percentile / max):'
          % head)
    per_frame(lambda c: (c.err, c.stream_err), (50, 99, 100), '%.3g')
    if not result['stateful']:
        print('  (no stream run: the graph has no state input)')
    elif result['stream_broken'] is not None:
        print('  (no stream run: at frame %d the recorded state does not '
              'continue the frame before)' % result['stream_broken'])
    elif checks[0].stream is None:
        print('  (no stream run: the frames are not one recorded stream per '
              'source, e.g. a --select artifact or --frames; pass --against '
              'with a capture of whole recordings)')
    base = [c for c in checks if not c.trimmed]
    main = max(base, key=lambda c: c.bits)
    narrow = min(base, key=lambda c: c.bits)
    steps = main.steps(rms)
    print()
    print('tensors, worst frame first (%s grid; "%s chain" = the same frame '
          'on %d bits)' % (main.label, narrow.label, narrow.bits))
    print('  %-34s %-10s %-22s %8s %8s %9s %9s %8s %9s %6s %11s  %s' % (
        'tensor', 'op', 'range', 'chain', 'own', 'rms', 'err', 'steps',
        'clip', '<%.3g' % below, '%s chain' % narrow.label, 'frame'))
    for c in np.argsort(main.chain.min(axis=0), kind='stable')[:top]:
        j = int(main.chain[:, c].argmin())
        name = names[c]
        print('  %-34s %-10s %-22s %8.5f %8.5f %9.3g %9.3g %8.3g %8.2f%% '
              '%5.1f%% %11.5f  %s' % (
                  name[-34:], ops[c][:10], '%.4g..%.4g' % (
                      main.ranges.lo[name], main.ranges.hi[name]),
                  main.chain[j, c], main.own[j, c], rms[j, c],
                  main.err[j, c], steps[j, c], 100 * main.clip[j, c],
                  100 * float(np.mean(main.chain[:, c] < below)),
                  narrow.chain[j, c], result['sources'][j]))

    def frame_line(j):
        return '  %s: output %.5f rms %.3g err %.3g' % (
            result['sources'][j], main.chain[j, col], rms[j, col],
            main.err[j, col])

    listed = min(WORST_FRAMES, len(result['frames']))
    print()
    print('where the loss starts on the worst %d frames of %s (%s): the '
          'first tensor, in graph order, below %.3g' % (
              listed, head, main.label, below))
    for j in np.argsort(main.chain[:, col], kind='stable')[:listed]:
        low = np.flatnonzero(main.chain[j] < below)
        if not low.size:
            print('%s; no tensor below %.3g' % (frame_line(j), below))
            continue
        c = int(low[0])
        print('%s; first %s (%s) chain %.5f own %.5f rms %.3g err %.3g '
              'steps %.3g clip %.2f%%'
              % (frame_line(j), names[c], ops[c], main.chain[j, c],
                 main.own[j, c], rms[j, c], main.err[j, c], steps[j, c],
                 100 * main.clip[j, c]))
    print()
    print('the %d frames of %s with the largest error (%s; a non-finite '
          'error first):' % (listed, head, main.label))
    err = main.err[:, col]
    for j in np.argsort(-np.where(np.isnan(err), np.inf, err),
                        kind='stable')[:listed]:
        print(frame_line(j))
    trimmed = next((c.ranges for c in checks if c.trimmed), None)
    if trimmed is not None:
        full = main.ranges
        print()
        print('trimmed ranges (lo..hi) that differ, for the converter\'s '
              'manual ranges:')
        moved = set()
        for name in result['inputs'] + names:
            width = full.hi[name] - full.lo[name]
            if width > 0 and max(abs(trimmed.lo[name] - full.lo[name]),
                                 abs(trimmed.hi[name] - full.hi[name])) \
                    > TRIM_SHOWN * width:
                moved.add(name)
                print('  %-40s %.6g..%.6g  (was %.6g..%.6g)' % (
                    name, trimmed.lo[name], trimmed.hi[name],
                    full.lo[name], full.hi[name]))
        for name in sorted((result['trim_only'] or set()) - moved):
            print('  %s: unchanged (its own extremes are kept, or another '
                  'tensor sharing its range sets it)' % name)
    print()
    print('own above chain: the loss comes with the inputs; own low with '
          'clip 0 and few steps: values elsewhere set a range wide for this '
          'frame (near zero the cosine is unstable: err, in the tensor\'s '
          'units, says how much is lost); clip > 0: the frame goes past the '
          'range.')


def save(result, path):
    arrays = {'names': np.array(result['names']),
              'ops': np.array(result['ops']),
              'frames': result['frames'],
              'sources': np.array(result['sources']),
              'rms': result['rms']}
    for check in result['checks']:
        arrays.update({check.key + '_own': check.own,
                       check.key + '_chain': check.chain,
                       check.key + '_err': check.err,
                       check.key + '_clip': check.clip,
                       check.key + '_steps': check.steps(result['rms'])})
        if check.stream is not None:
            arrays[check.key + '_stream'] = check.stream
            arrays[check.key + '_stream_err'] = check.stream_err
    np.savez_compressed(path, **arrays)


def _frames(text, count):
    out = []
    for part in text.split(','):
        a, sep, z = part.partition(':')
        if sep:
            out.extend(range(int(a or 0), int(z) if z else count))
        else:
            out.append(int(a))
    index = np.unique(np.asarray(out, dtype=np.int64))
    if index.size == 0 or index[0] < 0 or index[-1] >= count:
        raise ValueError('--frames must lie in 0..%d' % (count - 1))
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('artifact', help='the calibration artifact given to '
                                         'the converter')
    parser.add_argument('--against', default=None,
                        help='check the frames of this artifact (same graph) '
                             'instead of the calibration frames')
    parser.add_argument('--onnx', default=None, metavar='PATH',
                        help='the graph (default: the one beside the '
                             'calibration artifact)')
    parser.add_argument('--bits', type=ca._bits, default=DEFAULT_BITS,
                        help='activation widths, e.g. 8,16 (default '
                             '%(default)s)')
    parser.add_argument('--scheme', choices=ca.SCHEMES, default='asym',
                        help='grid of the graph inputs (state inputs take '
                             'sym under asym), as calib_analyze.py')
    parser.add_argument('--no-share', action='store_true',
                        help='every tensor on its own range')
    parser.add_argument('--trim', type=float, default=0.0, metavar='PCT',
                        help='also check ranges set without the PCT %% most '
                             'extreme calibration frames on each side')
    parser.add_argument('--trim-only', default=None, metavar='NAMES',
                        help='comma-separated tensors --trim applies to '
                             '(default: all)')
    parser.add_argument('--frames', default=None, metavar='LIST',
                        help='frames to check, e.g. 120,300:340 (default: '
                             'all; the stream run needs all)')
    parser.add_argument('--below', type=float, default=DEFAULT_BELOW,
                        help='cosine counted as a drop (default %(default)s)')
    parser.add_argument('--top', type=int, default=TOP,
                        help='tensors listed (default %(default)s)')
    parser.add_argument('--save', default=None, metavar='NPZ',
                        help='write every per-frame number here (per width: '
                             '_own, _chain, _err, _clip, _steps, and with a '
                             'stream run _stream, _stream_err)')
    args = parser.parse_args(argv)
    if not 0 <= args.trim < 50:
        parser.error('--trim must be within 0..50')
    if args.trim_only and not args.trim:
        parser.error('--trim-only needs --trim')
    with ca._graph_usage(parser):
        cal = ca.load_artifact(args.artifact, args.onnx)
        graph = ca.graph_path(cal, args.onnx)
        target = cal
        if args.against:
            target = ca.load_artifact(args.against, graph)
            for warning in ca.check_pair(cal, target):
                print('warning: ' + warning)
        frames = _frames(args.frames, target.frames) if args.frames else None
        trim_only = (set(filter(None, args.trim_only.split(',')))
                     if args.trim_only else None)
        print('calibration %s (%d frames), checking %s, graph %s' % (
            cal.path, cal.frames, target.path, graph))
        result = run(cal, target, graph, args.bits, args.scheme,
                     not args.no_share, args.trim, trim_only, frames,
                     ca.progress_line)
    print_report(result, args.below, args.top)
    if args.save:
        save(result, args.save)
        print('per-frame numbers -> %s' % args.save)
    return 0


if __name__ == '__main__':
    sys.exit(main())
