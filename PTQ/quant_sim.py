#!/usr/bin/env python3
r"""How much of a graph's float result min/max quantisation keeps, per tensor
and per frame.

    python3 PTQ/quant_sim.py calib/sel --onnx calib/model.onnx
    python3 PTQ/quant_sim.py calib/sel --against calib/bad.npz --trim 0.5

The calibration artifact is the one given to the converter. Every graph input
and every float tensor inside the graph takes the range of the values it
reaches over those frames, replayed through the float graph as the converter
does (``calib_analyze.py``'s replay).  Tensors joined by a Concat, Slice,
Split, Pad, Gather or a layout operator share one range (``--no-share``: only
a layout operator's, which moves no value).  A state input and the output
that continues it always share one range: the board binds the pair in place
and refuses one whose scales differ, so the output's codes are the next
frame's input.  A group holding a state port uses a symmetric grid, since
those ports need zero point 0.  The state inputs and the outputs that
continue them are the graph's ``state_handoff`` metadata (without it, each
input with a ``<name>_out`` output).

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

``--sensitivity`` measures, for each group of tensors sharing one range,
the output's error with that group alone quantised on the widest grid of
``--bits`` (each frame on its recorded float state unless the group holds
it, as ``chain``), and lists the groups by that error and its share of the
``chain`` error with every group quantised: which ranges the output's loss
comes from.  A share is one group alone against all of them together: the
groups' errors add, grow or cancel as they pass through the graph, so the
shares need not add up to 100% and a share is not what leaving that group in
float would save (quantise everything but it to know that).  Error that
circulates through the recurrent state (``stream``) is not attributed.

``--trim PCT`` repeats the check with each range set without the PCT % most
extreme calibration frames on each side (``--trim-only`` names the tensors to
trim) and prints the narrower ranges, to try with the converter's manual
ranges.

``--fuse`` models a converter that runs a Conv, ConvTranspose or Gemm and the
activation reading its output as one operator (``--fuse-ops``, default Relu,
PRelu, LeakyRelu, Clip; an activation that acts per element): when that
activation is the output's only reader, taking it as its data input, and the
output is no graph output, the output is never quantised, and it leaves the
tensors, the range groups and ``--sensitivity``.  The report lists the pairs,
to hold against the converter's layer list.

``--channels NAMES`` lists, for each named tensor (a graph input or a
followed tensor), the largest |value| of each channel (axis 1, where a Conv
puts its channels) over the checked frames (the calibration frames unless
``--against``), its median frame RMS in values
and grid steps, and the frames on which it passes the median of the
channels' largest |values| (those not at zero); the tensors that share its
range, with their own extremes; and the tensor's largest |value| left were
its few largest channels scaled down to the next.  It tells
whether a few channels set the range, which a per-channel rescaling folded
into the weights around the tensor narrows, or every channel reaches it on
some frames, which only a narrower range (``--trim``) changes
(``calib_analyze.py`` names a channel that holds a tensor's extremes over
the pool; this sets the channels against the grid).

``--spikes FRAMES`` (numbered as ``--frames``, among the checked frames)
lists, for each of those frames, the quantised tensors whose largest |value|
on it passes one step of their grid and ``--spike-ratio`` (default 10) times
that of their median checked frame, in graph order with the inputs first,
and marks ``start`` on one whose operands are all traced and none listed:
where an event that sets a range may start (an operand whose peak an offset
hides does not count as listed).  A state input holds what the frame
before wrote (the report names
that output), so an event that starts there began a frame earlier; the
frames of a ``--select`` artifact are not consecutive, so trace one on a
capture of whole recordings (``--against``).

Not modelled: weights stay float (``--bits`` is the activations' width, so
8 against 16 compares A8 with A16, not W8A16 with W16A16), a fusion other
than ``--fuse``'s,
table-based activations, the gates inside a recurrent operator, and any rule
of the converter beyond the range sharing above.  When the converter's cosine
of a layer on a frame matches ``chain``, min/max grids explain it; when it
matches the 8-bit column of a 16-bit conversion, that node ran on 8 bits;
when it is far below both, the converter does something this model does
not.  This tool is part of the ``calib_analyze.py`` family and uses its
internals.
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
SENSITIVITY_PROGRESS = 10    # range groups between progress lines
CONTINUE_TOL = 1e-2          # a recorded state this close continues a stream
CHANNEL_CUTS = (1, 2, 4, 8)  # largest channels scaled down, for --channels
SPIKE_RATIO = 10.0           # --spikes: times the median frame's peak
# Operators that move values unchanged: their data inputs (every input of a
# Concat, the first of the others) and outputs share one scale.
SHARE_OPS = frozenset(('Concat', 'Slice', 'Split', 'Pad', 'Gather')) \
    | ca.UNFOLLOWED_OPS
# --fuse: operators whose output an activation of FUSE_OPS (by default) reads
# inside the same operator.
FUSE_PRODUCERS = frozenset(('Conv', 'ConvTranspose', 'Gemm'))
FUSE_OPS = frozenset(('Relu', 'PRelu', 'LeakyRelu', 'Clip'))
FUSABLE_OPS = ca.ACTIVATION_OPS - {'Softmax', 'LogSoftmax'}   # per element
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


def share_groups(nodes, names, pairs):
    """name -> id of the group of ``names`` that share one scale: each state
    input with the output that continues it (``pairs``), and the tensors a
    ``SHARE_OPS`` operator among ``nodes`` joins."""
    union = _Union()
    for state, out in pairs:
        union.join(state, out)
    for node in nodes:
        if node.op_type not in SHARE_OPS or not node.output:
            continue
        data = node.input if node.op_type == 'Concat' else node.input[:1]
        for item in (*data, *node.output):
            if item:
                union.join(item, node.output[0])
    return {name: union.find(name) for name in names}


def fused_outputs(model, activations):
    """name -> the output of the activation, for each output of a
    ``FUSE_PRODUCERS`` node that no graph output is and that one node alone
    reads: an operator of ``activations`` taking it as its data input.  The
    pair runs as one operator, so that output is never quantised."""
    readers = {}
    for node in model.graph.node:
        for slot, item in enumerate(node.input):
            readers.setdefault(item, []).append((node, slot))
    heads = {value.name for value in model.graph.output}
    out = {}
    for node in model.graph.node:
        if node.op_type not in FUSE_PRODUCERS:
            continue
        name = node.output[0]
        use = readers.get(name, [])
        if name in heads or len(use) != 1:
            continue
        act, slot = use[0]
        if slot == 0 and act.op_type in activations:
            out[name] = act.output[0]
    return out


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


def error_rms(a, b):
    """The RMS of ``b - a`` (``a`` float64)."""
    d = np.asarray(b, dtype=np.float64).ravel() - a.ravel()
    return float(np.sqrt(d @ d / d.size))


def compare(a, b, na):
    """``cosine(a, b, na)`` and ``error_rms(a, b)``."""
    b = np.asarray(b, dtype=np.float64)
    return cosine(a, b, na), error_rms(a, b)


def calibration_extremes(cal, graph_path, skip=frozenset()):
    """Per-frame minimum and maximum of every quantised input and every
    followed tensor but ``skip`` over the calibration frames, the names and
    operator types of those tensors, and the tensors each reads (through a
    tensor of ``skip``, what that one reads)."""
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
    names, ops = [], []
    for col, (name, op) in enumerate(zip(layers['names'], layers['ops'])):
        if name in skip:
            continue
        names.append(name)
        ops.append(op)
        frame_min[name] = layers['frame_min'][:, col].astype(np.float64)
        frame_max[name] = layers['frame_max'][:, col].astype(np.float64)
    reads = dict(zip(layers['names'], layers['operands']))

    def operands(items):
        return [source for item in items for source in (
            operands(reads[item]) if item in skip else [item])]

    return frame_min, frame_max, names, ops, {
        name: operands(reads[name]) for name in names}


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
        recorded state at a source's first frame).  The carried output is
        quantised on entry, on the grid it shares with its output: the
        board's in-place copy of the output's codes."""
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


def _discontinuity(feed, carry, pairs):
    """(state input, relative L2 difference) of the first recorded state of a
    frame that is not the float graph's state output of the frame before
    within ``CONTINUE_TOL``, or None.  The capture records the training
    framework's state and the replay is ONNX Runtime's, so a stream differs
    only by float rounding; a frame of another stream differs by its size."""
    for name, _ in pairs:
        a = np.asarray(feed[name], dtype=np.float64)
        b = np.asarray(carry[name], dtype=np.float64)
        diff = float(np.linalg.norm(a - b))
        scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
        if diff > CONTINUE_TOL * scale:
            return name, diff / scale
    return None


def run(cal, target, graph_path, bits=DEFAULT_BITS, scheme='asym',
        share=True, trim=0.0, trim_only=None, frames=None, progress=None,
        sensitivity=False, fuse=None, channels=None, spikes=None):
    """Measure the frames of ``target`` (``frames``: indices, default all)
    against ranges from ``cal``; with ``sensitivity`` also each range
    group's own share of the output's error (``group_sensitivity``); with
    ``fuse`` (activation operator types) the outputs ``fused_outputs`` finds
    are not quantised; for each tensor of ``channels``, per frame and
    channel (axis 1), the largest |value| and the mean square; with
    ``spikes`` (frame numbers among those checked) every quantised tensor's
    largest |value| per frame."""
    index = (np.arange(target.frames) if frames is None
             else np.asarray(frames, dtype=np.int64))
    if spikes is not None and np.setdiff1d(spikes, index).size:
        raise ValueError('--spikes names frames that are not checked '
                         '(--frames): %s' % ', '.join(
                             map(str, np.setdiff1d(spikes, index))))
    model = ca._load_graph(graph_path)
    feed_names = [name for name, _, _ in ca._graph_inputs(model)]
    fused = None if fuse is None else fused_outputs(model, fuse)
    frame_min, frame_max, names, ops, reads = calibration_extremes(
        cal, graph_path, fused or frozenset())
    quantised = list(cal.names) + names
    watched = list(channels or ())
    for flag, wanted in (('--trim-only', trim_only or ()),
                         ('--channels', watched)):
        if set(wanted) - set(quantised):
            raise ValueError('%s names no quantised tensor (a float input or '
                             'a tensor the replay follows that is not fused):'
                             ' %s' % (flag, ', '.join(
                                 sorted(set(wanted) - set(quantised)))))
    pairs = state_pairs(model)
    state = [name for name, _ in pairs]
    ports = set(state) | {out for _, out in pairs}
    groups = share_groups([node for node in model.graph.node
                           if share or node.op_type in ca.UNFOLLOWED_OPS],
                          quantised + sorted(ports), pairs)
    port_groups = {groups.get(name, name) for name in ports}
    base = dict(ca._schemes(cal.names, set(state), scheme),
                **{name: ca.LAYER_SCHEME for name in names})

    def ranges(cut):
        return Ranges.build(frame_min, frame_max, port_groups, groups, base,
                            cut, trim_only)

    starts = ca.segment_starts(target, state) if state else [0]
    reliable = (len(starts) == len(target.report.get('source_files') or [])
                and 'selection' not in target.report)
    sources = _frame_sources(target, index, starts, reliable)
    starts = set(starts)
    stream = frames is None and bool(pairs) and reliable
    feeds = [{name: target.arrays[name][frame] for name in feed_names}
             for frame in index]
    float_session = ca.make_session(ca.with_outputs(model, names))
    first = float_session.run(names, feeds[0])
    odd = [name for name in cal.names
           if cal.arrays[name].dtype != np.float32] + [
        name for name, value in zip(names, first)
        if value.dtype != np.float32]
    if odd:
        raise ValueError('the quantised copy handles float32 tensors only: %s'
                         % ', '.join(odd[:5]))
    sample = dict(zip(names, first), **feeds[0])
    for name in watched:
        if sample[name].ndim < 2:
            raise ValueError('--channels: %s has no axis 1 (shape %s)' % (
                name, list(sample[name].shape)))
    peak = {name: np.zeros((len(index), sample[name].shape[1]))
            for name in watched}
    ms = {name: np.zeros_like(peak[name]) for name in watched}
    frame_peak = (None if spikes is None
                  else np.zeros((len(index), len(quantised))))
    sets = [(False, ranges(0.0))] + ([(True, ranges(trim))] if trim else [])
    checks = [Check(b, grid, trimmed, model, quantised, names, len(index),
                    pairs, stream) for trimmed, grid in sets for b in bits]
    heads = [_followed(model, value.name, set(names))
             for value in model.graph.output]
    head = next((name for name in heads if name), names[-1])
    fetch = names + [out for _, out in pairs if out not in names]
    rms = np.zeros((len(index), len(names)), dtype=np.float32)
    broken = carry = None
    for j, frame in enumerate(index):
        feed = feeds[j]
        values = float_session.run(fetch, feed)
        layer = [value.astype(np.float64) for value in values[:len(names)]]
        norms = [float(value.ravel() @ value.ravel()) for value in layer]
        rms[j] = np.sqrt([n / value.size for n, value in zip(norms, layer)])
        start = int(frame) in starts
        if stream and broken is None and carry is not None and not start:
            gap = _discontinuity(feed, carry, pairs)
            if gap is not None:
                broken = (int(frame),) + gap
        by_name = dict(zip(fetch, values))
        carry = {name: by_name[out] for name, out in pairs}
        for name in watched:
            value = by_name[name] if name in by_name else feed[name]
            axes = tuple(a for a in range(value.ndim) if a != 1)
            peak[name][j] = np.maximum(value.max(axis=axes),
                                       -value.min(axis=axes))
            ms[name][j] = np.mean(np.square(value, dtype=np.float64),
                                  axis=axes)
        if frame_peak is not None:
            frame_peak[j] = [max(value.max(), -value.min()) for value in
                             [feed[name] for name in cal.names] + layer]
        for check in checks:
            check.measure(j, feed, layer, norms)
            if stream and broken is None:
                check.measure_stream(j, feed, layer, norms, start)
        if progress and (j + 1) % PROGRESS_FRAMES == 0:
            progress(j + 1)
    if broken is not None:
        for check in checks:
            check.stream = check.stream_err = None
    result = {'names': names, 'ops': ops, 'fused': fused,
              'inputs': list(cal.names), 'frames': index, 'sources': sources,
              'head': head, 'checks': checks, 'rms': rms,
              'stream_broken': broken, 'stateful': bool(pairs),
              'trim_only': trim_only, 'calibration_frames': cal.frames,
              'channels': {name: (peak[name], ms[name]) for name in watched},
              'extent': {name: (float(frame_min[name].min()),
                                float(frame_max[name].max()))
                         for name in frame_min} if watched else {},
              'spikes': None if frame_peak is None else {
                  'rows': np.flatnonzero(np.isin(index, spikes)),
                  'peak': frame_peak, 'reads': reads,
                  'pairs': dict(pairs),
                  'consecutive': reliable and broken is None}}
    if sensitivity:
        main = widest(checks)
        result['sensitivity'] = group_sensitivity(
            model, feeds, main.ranges, main.bits, head,
            _groups_line if progress else None)
    return result


def widest(checks):
    """The untrimmed check of the widest grid."""
    return max((c for c in checks if not c.trimmed), key=lambda c: c.bits)


def group_sensitivity(model, feeds, ranges, bits, head, progress=None):
    """Per range group (the tensors sharing one range): the RMS error of
    ``head`` on each frame of ``feeds`` with that group alone quantised, the
    frame's recorded state inputs float unless the group holds them.  A
    group none of whose tensors ``head`` depends on is not run (zero)."""
    graph = ca.with_outputs(model, [head])
    plain = ca.make_session(graph)
    float_head = [plain.run([head], feed)[0] for feed in feeds]
    reach = _ancestors(model.graph, head)
    groups = list(ranges.groups.values())
    err = np.zeros((len(groups), len(feeds)), dtype=np.float32)
    for g, members in enumerate(groups):
        if progress and g and g % SENSITIVITY_PROGRESS == 0:
            progress(g, len(groups))
        if reach.isdisjoint(members):
            continue
        session = ca.make_session(quantised_graph(graph, ranges, members,
                                                  bits))
        fetch = [head + SUFFIX if head in members else head]
        for j, feed in enumerate(feeds):
            err[g, j] = error_rms(float_head[j], session.run(fetch, feed)[0])
    return {'bits': bits, 'groups': groups, 'err': err}


def _ancestors(graph, name):
    """``name`` and every tensor it is computed from."""
    producer = {out: node for node in graph.node for out in node.output}
    seen, todo = set(), [name]
    while todo:
        item = todo.pop()
        if item in seen:
            continue
        seen.add(item)
        node = producer.get(item)
        if node is not None:
            todo.extend(value for value in node.input if value)
    return seen


def _groups_line(done, total):
    print('  %d of %d range groups' % (done, total), flush=True)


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

def print_report(result, below=DEFAULT_BELOW, top=TOP,
                 spike_ratio=SPIKE_RATIO):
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
    if result['fused'] is not None:
        print('%d outputs run fused with the activation reading them, not '
              'quantised' % len(result['fused']))
        for name, act in sorted(result['fused'].items()):
            print('  %s -> %s' % (name, act))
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
        print('  (no stream run: at frame %d the recorded %s differs from the '
              'float graph\'s output of the frame before by %.3g of its size)'
              % result['stream_broken'])
    elif checks[0].stream is None:
        print('  (no stream run: the frames are not one recorded stream per '
              'source, e.g. a --select artifact or --frames; pass --against '
              'with a capture of whole recordings)')
    main = widest(checks)
    narrow = min((c for c in checks if not c.trimmed), key=lambda c: c.bits)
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
    if 'sensitivity' in result:
        _print_sensitivity(result, main, col, top)
    if result['channels']:
        _print_channels(result, main, top)
    if result['spikes'] is not None:
        _print_spikes(result, main, spike_ratio, top)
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


def _print_sensitivity(result, main, col, top):
    """The range groups by the output error each causes alone."""
    sens = result['sensitivity']
    op = dict(zip(result['names'], result['ops']))
    whole = float(np.mean(np.square(main.err[:, col], dtype=np.float64)))
    power = np.mean(np.square(sens['err'], dtype=np.float64), axis=1)
    print()
    print('output %s error with one range group quantised alone (%d-bit): '
          'error RMS over the frames, its power as a share of the error with '
          'every group quantised (RMS %.3g; the shares need not add up to '
          '100%%, and none is what leaving that group in float would save), '
          'the largest frame' % (result['head'], sens['bits'],
                                         np.sqrt(whole)))
    print('  %-40s %-10s %7s %-22s %9s %7s %9s  %s' % (
        'group (first member)', 'op', 'members', 'range', 'err RMS', 'share',
        'max err', 'frame'))
    rank = np.where(np.isnan(power), np.inf, power)
    for g in np.argsort(-rank, kind='stable')[:top]:
        if rank[g] == 0:
            break
        members = sens['groups'][g]
        first = members[0]
        row = sens['err'][g]
        j = int(np.argmax(np.where(np.isnan(row), np.inf, row)))
        share = ('%6.1f%%' % (100 * power[g] / whole)
                 if np.isfinite(whole) and whole > 0 else '    n/a')
        print('  %-40s %-10s %7d %-22s %9.3g %s %9.3g  %s' % (
            first[-40:], op.get(first, 'input')[:10], len(members),
            '%.4g..%.4g' % (main.ranges.lo[first], main.ranges.hi[first]),
            np.sqrt(power[g]), share, row[j], result['sources'][j]))


def _print_channels(result, main, top):
    """Per tensor of --channels: its range, the tensors sharing it, and its
    ``top`` largest channels (a non-finite one first)."""
    groups = main.ranges.groups.values()
    op = dict(zip(result['names'], result['ops']))
    for name, (peak, ms) in result['channels'].items():
        most = peak.max(axis=0)
        rms = np.median(np.sqrt(ms), axis=0)
        order = np.argsort(-np.where(np.isnan(most), np.inf, most),
                           kind='stable')
        ranked = most[order]
        # A channel that stays at zero (a rectifier's) needs no steps.
        live = most[np.isfinite(most) & (most > 0)]
        median = float(np.median(live)) if live.size else 0.0
        step = main.ranges.levels(name, main.bits)[0]
        print()
        print('channels of %s (%s; axis 1, %d channels) over the %d checked '
              'frames; its %s range from the calibration frames %.4g..%.4g, '
              'step %.3g' % (name, op.get(name, 'input'), len(most),
                             len(peak), main.label, main.ranges.lo[name],
                             main.ranges.hi[name], step))
        members = next(m for m in groups if name in m)
        if len(members) > 1:
            print('  the range it shares (each tensor\'s own extremes): '
                  + ', '.join('%s %.4g..%.4g' % ((m,) + result['extent'][m])
                              for m in members))
        print('  %8s %10s %10s %8s %16s  %s' % (
            'channel', 'max |x|', 'median rms', 'steps',
            'frames > %.3g' % median, 'frame of the max'))
        for c in order[:top]:
            print('  %8d %10.4g %10.4g %8.3g %16d  %s' % (
                c, most[c], rms[c], rms[c] / step if step > 0 else np.inf,
                np.count_nonzero(peak[:, c] > median),
                result['sources'][int(np.nanargmax(peak[:, c]))
                                  if np.isfinite(peak[:, c]).any() else 0]))
        cuts = ', '.join('n=%d %.4g (%.3gx smaller)' % (
            n, ranked[n], ranked[0] / ranked[n] if ranked[n] > 0 else np.inf)
            for n in CHANNEL_CUTS if n < len(ranked))
        print('  median of the non-zero channel maxima %.4g%s' % (
            median, '; this tensor\'s largest |x| with its n largest channels '
            'scaled down to the next: ' + cuts if cuts else ''))
    print('  ("frames > m": the frames on which the channel passes the median '
          'm; many: the channel is large throughout, few: on a few frames. '
          'The shared range narrows only if the tensors that set it narrow '
          'too.)')


def _print_spikes(result, main, ratio, top):
    """Per frame of --spikes: the tensors, in graph order, whose largest
    |value| on it passes one step of their grid (``main``'s) and ``ratio``
    times that of their median frame (a non-finite one always), marking
    ``start`` on one whose operands are all traced and none listed; the
    ``top`` first and every ``start``."""
    spikes = result['spikes']
    names = result['inputs'] + result['names']
    op = dict(zip(result['names'], result['ops']))
    traced = set(names)
    peak = np.where(np.isnan(spikes['peak']), np.inf, spikes['peak'])
    median = np.median(peak, axis=0)
    step = np.array([main.ranges.levels(name, main.bits)[0]
                     for name in names])
    hit = (peak > step) & (peak >= ratio * median)
    print()
    print('spikes: the tensors whose largest |value| on the frame passes one '
          '%s step and %gx that of their median frame over the %d checked '
          'frames, in graph order (inputs first); "start": every tensor it '
          'reads is traced and none is listed, so an event may start there'
          % (main.label, ratio, len(peak)))
    if result['stateful'] and not spikes['consecutive']:
        print('  (the frames of this artifact are not one stream per '
              'source: the frame before a listed one may not be the frame a '
              'state input holds)')
    for j in spikes['rows']:
        found = np.flatnonzero(hit[j])
        listed = {names[k] for k in found}
        starts = {k for k in found
                  if set(spikes['reads'].get(names[k], ())) <= traced
                  and listed.isdisjoint(spikes['reads'].get(names[k], ()))}
        shown = [k for n, k in enumerate(found) if n < top or k in starts]
        print('  frame %s: %d tensors, %d marked start' % (
            result['sources'][j], found.size, len(starts)))
        if shown:
            print('    %-40s %-10s %10s %10s %10s' % (
                'tensor', 'op', 'peak', 'median', 'times'))
        for k in shown:
            name = names[k]
            times = (peak[j, k] / median[k]
                     if np.isfinite(peak[j, k]) and median[k] > 0 else np.inf)
            note = 'start' if k in starts else ''
            if name in spikes['pairs']:
                note += ' (holds %s of the frame before)' % (
                    spikes['pairs'][name])
            print('    %-40s %-10s %10.4g %10.4g %9.3gx  %s' % (
                name[-40:], op.get(name, 'input')[:10], peak[j, k],
                median[k], times, note.strip()))
        if found.size > len(shown):
            print('    ... and %d more' % (found.size - len(shown)))


def save(result, path):
    arrays = {'names': np.array(result['names']),
              'ops': np.array(result['ops']),
              'frames': result['frames'],
              'sources': np.array(result['sources']),
              'rms': result['rms']}
    if result['fused'] is not None:
        arrays['fused'] = np.array(sorted(result['fused'].items()),
                                   dtype=str).reshape(-1, 2)
    for check in result['checks']:
        arrays.update({check.key + '_own': check.own,
                       check.key + '_chain': check.chain,
                       check.key + '_err': check.err,
                       check.key + '_clip': check.clip,
                       check.key + '_steps': check.steps(result['rms'])})
        if check.stream is not None:
            arrays[check.key + '_stream'] = check.stream
            arrays[check.key + '_stream_err'] = check.stream_err
    if 'sensitivity' in result:
        sens = result['sensitivity']
        arrays['sensitivity_err'] = sens['err']
        arrays['sensitivity_groups'] = np.array(json.dumps(sens['groups']))
        arrays['sensitivity_bits'] = np.int64(sens['bits'])
    if result['spikes'] is not None:
        arrays['peak'] = result['spikes']['peak']
        arrays['peak_tensors'] = np.array(result['inputs'] + result['names'],
                                          dtype=str)
    if result['channels']:
        arrays['channel_tensors'] = np.array(list(result['channels']),
                                             dtype=str)
        for k, (peak, ms) in enumerate(result['channels'].values()):
            arrays['channel_peak_%d' % k] = peak
            arrays['channel_ms_%d' % k] = ms
    np.savez_compressed(path, **arrays)


def _frames(text, count, flag='--frames'):
    if not text.strip():
        raise ValueError('%s names no frame' % flag)
    out = []
    for part in text.split(','):
        a, sep, z = part.partition(':')
        if sep:
            out.extend(range(int(a or 0), int(z) if z else count))
        else:
            out.append(int(a))
    index = np.unique(np.asarray(out, dtype=np.int64))
    if index.size == 0 or index[0] < 0 or index[-1] >= count:
        raise ValueError('%s must lie in 0..%d' % (flag, count - 1))
    return index


def _names(text):
    """The non-empty items of a comma-separated list, stripped."""
    return [item.strip() for item in text.split(',') if item.strip()]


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
                        help='every tensor on its own range, except across '
                             'a layout operator and between a state input and '
                             'its output')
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
    parser.add_argument('--sensitivity', action='store_true',
                        help='also quantise each range group alone on the '
                             'widest grid of --bits and list the groups by the '
                             'output error each causes (not what leaving a '
                             'group in float would save)')
    parser.add_argument('--fuse', action='store_true',
                        help='a Conv, ConvTranspose or Gemm output that only '
                             'an activation of --fuse-ops reads runs fused '
                             'with it and is not quantised')
    parser.add_argument('--fuse-ops', default=None, metavar='OPS',
                        help='comma-separated activations --fuse joins '
                             '(default %s)' % ','.join(sorted(FUSE_OPS)))
    parser.add_argument('--channels', default=None, metavar='NAMES',
                        help='comma-separated tensors whose channels (axis '
                             '1, as a Conv\'s) to list: the largest |value| '
                             'of each over the checked frames and its median '
                             'frame RMS')
    parser.add_argument('--spikes', default=None, metavar='LIST',
                        help='frames to trace, e.g. 2,3,80:83 (among the '
                             'checked frames): the tensors, in graph order, '
                             'whose largest |value| on each is far above '
                             'their median frame\'s')
    parser.add_argument('--spike-ratio', type=float, default=SPIKE_RATIO,
                        metavar='R',
                        help='how far above (default %(default)g times)')
    parser.add_argument('--save', default=None, metavar='NPZ',
                        help='write every per-frame number here (per width: '
                             '_own, _chain, _err, _clip, _steps, and with a '
                             'stream run _stream, _stream_err; with '
                             '--sensitivity sensitivity_err, _groups, _bits; '
                             'with --fuse fused, conv and activation '
                             'output per row; with --channels '
                             'channel_tensors and per tensor k '
                             'channel_peak_k, channel_ms_k, frames x '
                             'channels; with --spikes peak, frames x '
                             'tensors, and peak_tensors)')
    args = parser.parse_args(argv)
    if not 0 <= args.trim < 50:
        parser.error('--trim must be within 0..50')
    if args.trim_only and not args.trim:
        parser.error('--trim-only needs --trim')
    if not (np.isfinite(args.spike_ratio) and args.spike_ratio > 0):
        parser.error('--spike-ratio must be a number above 0')
    for flag, text in (('--trim-only', args.trim_only),
                       ('--channels', args.channels)):
        if text is not None and not _names(text):
            parser.error('%s names no tensor' % flag)
    if args.fuse_ops is not None and not args.fuse:
        parser.error('--fuse-ops needs --fuse')
    fuse = None
    if args.fuse:
        fuse = FUSE_OPS if args.fuse_ops is None else frozenset(
            _names(args.fuse_ops))
        if not fuse or fuse - FUSABLE_OPS:
            parser.error('--fuse-ops takes activations that act per element '
                         '(%s): %s' % (', '.join(sorted(FUSABLE_OPS)),
                                       args.fuse_ops))
    with ca._graph_usage(parser):
        cal = ca.load_artifact(args.artifact, args.onnx)
        graph = ca.graph_path(cal, args.onnx)
        target = cal
        if args.against:
            target = ca.load_artifact(args.against, graph)
            for warning in ca.check_pair(cal, target):
                print('warning: ' + warning)
        frames = (_frames(args.frames, target.frames)
                  if args.frames is not None else None)
        spikes = (_frames(args.spikes, target.frames, '--spikes')
                  if args.spikes is not None else None)
        trim_only = set(_names(args.trim_only)) if args.trim_only else None
        print('calibration %s (%d frames), checking %s, graph %s' % (
            cal.path, cal.frames, target.path, graph))
        result = run(cal, target, graph, args.bits, args.scheme,
                     not args.no_share, args.trim, trim_only, frames,
                     ca.progress_line, args.sensitivity, fuse,
                     _names(args.channels or ''), spikes)
    print_report(result, args.below, args.top, args.spike_ratio)
    if args.save:
        save(result, args.save)
        print('per-frame numbers -> %s' % args.save)
    return 0


if __name__ == '__main__':
    sys.exit(main())
