"""``PTQ/quant_sim.py``: the float graph against its min/max-quantised copy."""

import json
import os
import sys

import numpy as np
import pytest

from calibration_io import write_calibration_artifact

onnx = pytest.importorskip('onnx')
ort = pytest.importorskip('onnxruntime')

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

_PTQ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'PTQ')
if _PTQ not in sys.path:
    sys.path.insert(0, _PTQ)

import calib_analyze as ca  # noqa: E402
import quant_sim as qs  # noqa: E402

FRAMES = 30         # per source
TINY, LARGE, BIAS = 0.01, 50.0, 0.1


def _save(nodes, inputs, outputs, inits, path, props=None):
    graph = helper.make_graph(nodes, 'sim', inputs, outputs, inits)
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    if props:
        helper.set_model_props(model, props)
    onnx.save(model, str(path))
    return str(path)


def _graph(path, out='h_out', handoff=False, gain=1.0, layout=False):
    """z = Relu(x) + mean(h) (the head); cat = Concat(0.01 x, 50 Relu(x));
    ``out`` = ``gain`` * Concat(h[:, 1:], mean(x) + 0.1), the state h
    continues (named in a ``state_handoff`` metadata entry with
    ``handoff``); a ``gain`` other than 1 is a Mul no sharing rule
    crosses (``hg``, behind an Identity with ``layout``)."""
    f = TensorProto.FLOAT
    nodes = [
        helper.make_node('Relu', ['x'], ['y']),
        helper.make_node('ReduceMean', ['h'], ['hm'], axes=[1], keepdims=1),
        helper.make_node('Add', ['y', 'hm'], ['z']),
        helper.make_node('Mul', ['x', 'tiny'], ['small']),
        helper.make_node('Mul', ['y', 'large'], ['big']),
        helper.make_node('Concat', ['small', 'big'], ['cat'], axis=1),
        helper.make_node('ReduceMean', ['x'], ['xm'], axes=[1], keepdims=1),
        helper.make_node('Add', ['xm', 'bias'], ['xb']),
        helper.make_node('Slice', ['h', 'one', 'two', 'axis'], ['tail']),
    ]
    if gain == 1.0:
        nodes.append(helper.make_node('Concat', ['tail', 'xb'], [out], axis=1))
    else:
        nodes += [helper.make_node('Concat', ['tail', 'xb'], ['hc'], axis=1),
                  helper.make_node('Mul', ['hc', 'gain'],
                                   ['hg' if layout else out])]
        if layout:
            nodes.append(helper.make_node('Identity', ['hg'], [out]))
    inits = [numpy_helper.from_array(np.float32(gain), 'gain'),
             numpy_helper.from_array(np.float32(TINY), 'tiny'),
             numpy_helper.from_array(np.float32(LARGE), 'large'),
             numpy_helper.from_array(np.float32(BIAS), 'bias')] + [
        numpy_helper.from_array(np.array([v], dtype=np.int64), name)
        for name, v in (('one', 1), ('two', 2), ('axis', 1))]
    return _save(nodes,
                 [helper.make_tensor_value_info('x', f, [1, 4]),
                  helper.make_tensor_value_info('h', f, [1, 2])],
                 [helper.make_tensor_value_info('z', f, [1, 4]),
                  helper.make_tensor_value_info('cat', f, [1, 8]),
                  helper.make_tensor_value_info(out, f, [1, 2])],
                 inits, path,
                 {'state_handoff': json.dumps({'h': out})} if handoff else None)


def _stream(x, sources=2, gain=1.0):
    """The state h each frame of ``x`` records, as a capture carries it:
    zero at the start of each source."""
    h = np.zeros((len(x), 1, 2), dtype=np.float32)
    per = len(x) // sources
    gain = np.float32(gain)
    for t in range(len(x)):
        if t % per:
            h[t, 0, 0] = gain * h[t - 1, 0, 1]
            h[t, 0, 1] = gain * (x[t - 1].mean(dtype=np.float32)
                                 + np.float32(BIAS))
    return h


def _x(seed=0, sources=2):
    rng = np.random.default_rng(seed)
    x = (0.5 * rng.standard_normal((sources * FRAMES, 1, 4))).astype(
        np.float32)
    x[0] = 0.0          # a silent first frame is not a state
    return x


def _artifact(tmp_path, name, x, h=None, sources=2, gain=1.0, **graph):
    out = tmp_path / (name + '.npz')
    h = _stream(x, sources, gain) if h is None else h
    write_calibration_artifact(
        out, {'x': x, 'h': h},
        {'frames': len(x),
         'source_files': ['s%d.wav' % k for k in range(sources)]}, 'npz')
    _graph(tmp_path / (name + '.onnx'), gain=gain, **graph)
    return ca.load_artifact(str(out))


def _run(cal, target=None, **kwargs):
    return qs.run(cal, target or cal, ca.graph_path(cal), **kwargs)


def _col(result, name):
    return result['names'].index(name)


def _check(result, label):
    return next(c for c in result['checks'] if c.label == label)


@pytest.mark.parametrize('kind', ['asym', 'sym', 'pow2'])
def test_the_inserted_nodes_quantise_as_calib_analyze_models(tmp_path, kind):
    path = _save([helper.make_node('Relu', ['x'], ['y'])],
                 [helper.make_tensor_value_info('x', TensorProto.FLOAT,
                                                [64])],
                 [helper.make_tensor_value_info('y', TensorProto.FLOAT,
                                                [64])],
                 [], tmp_path / 'relu.onnx')
    lo, hi = ca.grid_range(-0.7, 1.3, kind)
    ylo, yhi = ca.grid_range(0.0, 0.9, kind)   # y is clipped above 0.9
    ranges = qs.Ranges({'x': lo, 'y': ylo}, {'x': hi, 'y': yhi},
                       {'x': kind, 'y': kind}, {})
    session = ca.make_session(qs.quantised_graph(onnx.load(path), ranges,
                                             ['x', 'y'], 8))
    x = np.random.default_rng(1).uniform(-1.5, 1.5, 64).astype(np.float32)
    xq, yq = session.run(['x' + qs.SUFFIX, 'y' + qs.SUFFIX], {'x': x})
    want_x = ca.quantize(x.astype(np.float64), lo, hi, 8, kind)
    want_y = ca.quantize(np.maximum(want_x, 0), ylo, yhi, 8, kind)
    np.testing.assert_allclose(xq, want_x, atol=1e-6)
    np.testing.assert_allclose(yq, want_y, atol=1e-6)
    assert np.abs(xq - x).max() > 1e-3      # it does quantise


def test_a_wide_width_keeps_the_float_result(tmp_path):
    art = _artifact(tmp_path, 'pool', _x())
    result = _run(art, bits=(24,))
    check = result['checks'][0]
    assert check.chain.min() > 1 - 1e-6
    assert check.own.min() > 1 - 1e-6
    assert check.stream.min() > 1 - 1e-6
    assert check.clip.max() == 0
    assert 'sensitivity' not in result
    bound = 1e-5 * result['rms'].max()
    assert check.err.max() < bound and check.stream_err.max() < bound


def test_one_outlier_frame_costs_the_others_and_trim_gives_it_back(tmp_path):
    x = _x()
    cal_x = x.copy()
    cal_x[7] *= 1e4
    cal = _artifact(tmp_path, 'cal', cal_x)
    target = _artifact(tmp_path, 'held', x)
    result = _run(cal, target, bits=(8,), trim=2.0, share=False)
    col = _col(result, 'y')
    plain, trimmed = _check(result, '8-bit'), _check(result, '8-bit trimmed')
    assert np.median(plain.own[:, col]) < 0.9
    assert np.median(plain.steps(result['rms'])[:, col]) < 2
    assert plain.clip[:, col].max() == 0
    assert trimmed.own[1:, col].min() > 0.999
    assert trimmed.ranges.hi['y'] < plain.ranges.hi['y'] / 100


def test_the_error_is_the_quantised_copy_minus_the_float_tensor(tmp_path):
    x = _x()
    cal_x = x.copy()
    cal_x[7] *= 1e4
    result = _run(_artifact(tmp_path, 'cal', cal_x),
                  _artifact(tmp_path, 'held', x), bits=(8, 16), share=False)
    col = _col(result, 'y')
    y = np.maximum(x.astype(np.float64), 0)

    def frame_rms(v):
        return np.sqrt((v ** 2).reshape(len(x), -1).mean(axis=1))

    np.testing.assert_allclose(result['rms'][:, col], frame_rms(y),
                               rtol=1e-5)
    for check in result['checks']:
        r, bits = check.ranges, check.bits
        xq = ca.quantize(x.astype(np.float64), r.lo['x'], r.hi['x'], bits,
                         r.scheme['x'])
        yq = ca.quantize(np.maximum(xq, 0), r.lo['y'], r.hi['y'], bits,
                         r.scheme['y'])
        np.testing.assert_allclose(check.err[:, col], frame_rms(yq - y),
                                   rtol=1e-5, atol=1e-6)
    # On 8 bits every value of these frames rounds to zero: the cosine is
    # lost and the error is the whole float RMS.  On 16 bits the error stays
    # within the two grids' half steps.
    eight, sixteen = _check(result, '8-bit'), _check(result, '16-bit')
    assert np.median(eight.chain[:, col]) < 0.9
    np.testing.assert_allclose(eight.err[:, col], result['rms'][:, col],
                               rtol=1e-5)
    r = sixteen.ranges
    half = (qs.grid_levels(r.lo['x'], r.hi['x'], r.scheme['x'], 16)[0]
            + sixteen.step[col]) / 2
    assert sixteen.err[:, col].max() <= half


def test_the_report_lists_the_largest_errors_of_the_wider_copy(tmp_path,
                                                                capsys):
    result = _run(_artifact(tmp_path, 'pool', _x()), bits=(4, 8))
    main, col = _check(result, '8-bit'), _col(result, result['head'])
    order = [int(j) for j in np.argsort(-main.err[:, col], kind='stable')]
    main.err[9, col] = np.nan             # a non-finite error comes first
    qs.print_report(result)
    text = capsys.readouterr().out
    lines = text.split('with the largest error')[1].splitlines()[1:6]
    want = [9] + [j for j in order if j != 9][:4]
    assert [int(line.split()[0]) for line in lines] == want
    rms = result['rms']
    assert 'rms %.3g err %.3g' % (rms[want[1], col],
                                  main.err[want[1], col]) in lines[1]
    # A table row shows its own tensor's float RMS and the wider copy's
    # error on its frame.
    c = _col(result, 'y')
    j = int(main.chain[:, c].argmin())
    narrow = _check(result, '4-bit')
    assert '%9.3g' % narrow.err[j, c] != '%9.3g' % main.err[j, c]
    row = next(line for line in text.splitlines()
               if line.startswith('  ' + result['names'][c] + ' '))
    assert '%9.3g %9.3g' % (rms[j, c], main.err[j, c]) in row


def test_each_range_group_alone_moves_the_head_by_its_own_error(tmp_path,
                                                                capsys):
    x = _x()
    art = _artifact(tmp_path, 'pool', x)
    result = _run(art, bits=(4, 8), share=False, sensitivity=True)
    sens = result['sensitivity']
    assert sens['bits'] == 8
    r = _check(result, '8-bit').ranges
    by = {frozenset(members): sens['err'][g]
          for g, members in enumerate(sens['groups'])}

    def q(name, value):
        return ca.quantize(value, r.lo[name], r.hi[name], 8, r.scheme[name])

    def frame_rms(value):
        return np.sqrt((value ** 2).reshape(len(x), -1).mean(axis=1))

    # z = Relu(x) + mean(h): the state pair alone moves every element of z
    # by the change of the mean, x alone through the Relu.
    h, xs = art.arrays['h'].astype(np.float64), x.astype(np.float64)
    np.testing.assert_allclose(
        by[frozenset({'h', 'h_out'})],
        np.abs(q('h', h).mean(axis=(1, 2)) - h.mean(axis=(1, 2))),
        rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        by[frozenset({'x'})],
        frame_rms(np.maximum(q('x', xs), 0) - np.maximum(xs, 0)),
        rtol=1e-5, atol=1e-6)
    assert by[frozenset({'x'})].max() > 0
    # The head's own grid alone.
    z = np.maximum(xs, 0) + h.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(by[frozenset({'z'})], frame_rms(q('z', z) - z),
                               rtol=1e-5, atol=1e-6)
    # Groups the head does not read cost it nothing.
    for name in ('small', 'big', 'cat', 'xm', 'xb', 'tail'):
        assert by[frozenset({name})].max() == 0
    # The report lists the group of the largest error RMS first.
    qs.print_report(result)
    lines = capsys.readouterr().out.split('quantised alone')[1].splitlines()
    alone = np.sqrt(np.mean(np.square(sens['err'], dtype=np.float64), axis=1))
    assert lines[2].split()[0] == sens['groups'][int(alone.argmax())][0]
    whole = np.mean(np.square(_check(result, '8-bit').err[:, _col(
        result, 'z')], dtype=np.float64))
    assert '%.1f%%' % (100 * alone.max() ** 2 / whole) in lines[2].split()
    # Groups that cost nothing are not listed.
    assert not any(line.split()[:1] == ['cat'] for line in lines)
    # A group whose error is not finite comes first; a non-finite whole error
    # gives no share.
    small = next(g for g, members in enumerate(sens['groups'])
                 if 'small' in members)
    sens['err'][small, 3] = np.nan
    _check(result, '8-bit').err[3, _col(result, 'z')] = np.nan
    qs.print_report(result)
    first = capsys.readouterr().out.split('quantised alone')[1].splitlines()[2]
    assert first.split()[0] == 'small' and 'n/a' in first


def test_sensitivity_groups_are_the_shared_ranges(tmp_path):
    result = _run(_artifact(tmp_path, 'pool', _x()), bits=(8,),
                  sensitivity=True)
    sens = result['sensitivity']
    assert sens['groups'] == list(result['checks'][0].ranges.groups.values())
    by = {name: sens['err'][g] for g, members in enumerate(sens['groups'])
          for name in members}
    assert by['x'].max() > 0 and by['h'].max() > 0
    # small, big and cat share a Concat range the head does not read.
    assert {'small', 'big', 'cat'} <= next(
        set(m) for m in sens['groups'] if 'cat' in m)
    assert by['cat'].max() == 0


def test_a_frame_past_the_range_is_clipped(tmp_path):
    x = _x()
    loud = x.copy()
    loud[11] = np.abs(loud[11]) * 3 + 2.0     # every value above the range
    cal = _artifact(tmp_path, 'cal', x)
    result = _run(cal, _artifact(tmp_path, 'held', loud), bits=(16,),
                  share=False)
    check, col = result['checks'][0], _col(result, 'y')
    assert check.clip[11, col] == 1.0
    assert check.clip[np.arange(len(x)) != 11, col].max() == 0
    assert check.own[11, col] < 0.999


def test_a_concat_puts_its_inputs_on_one_range(tmp_path):
    art = _artifact(tmp_path, 'pool', _x())
    shared = _run(art, bits=(8,))
    alone = _run(art, bits=(8,), share=False)
    r, a = shared['checks'][0].ranges, alone['checks'][0].ranges
    assert (r.lo['small'], r.hi['small']) == (r.lo['cat'], r.hi['cat'])
    assert r.hi['small'] == pytest.approx(a.hi['big'])
    assert a.hi['small'] < a.hi['big'] / 100
    col = _col(shared, 'small')
    assert np.median(shared['checks'][0].own[1:, col]) < 0.9
    assert np.median(alone['checks'][0].own[1:, col]) > 0.99
    # The state's group (h, its slice, the new value, h_out) needs zero
    # point 0; without sharing only the ports themselves do.
    for name in ('h', 'tail', 'xb', 'h_out'):
        assert r.scheme[name] == 'sym'
    assert r.scheme['y'] == r.scheme['xm'] == 'asym'
    assert a.scheme['h'] == a.scheme['h_out'] == 'sym'
    assert a.scheme['xb'] == 'asym'


def test_the_stream_carries_the_quantised_state(tmp_path):
    art = _artifact(tmp_path, 'pool', _x())
    result = _run(art, bits=(3,))
    assert result['stream_broken'] is None
    check = result['checks'][0]
    col = _col(result, 'z')
    starts = [0, FRAMES]
    # A source's first frame starts from the recorded (zero) state.
    np.testing.assert_allclose(check.stream[starts, col],
                               check.chain[starts, col], atol=1e-6)
    np.testing.assert_allclose(check.stream_err[starts, col],
                               check.err[starts, col], atol=1e-6)
    # Later the carried state is this copy's own, not the recorded float one.
    assert np.abs(check.stream[:, col] - check.chain[:, col]).max() > 1e-3
    assert np.abs(check.stream_err[:, col] - check.err[:, col]).max() > 1e-3
    assert result['sources'][FRAMES + 2] == '%d s1.wav:2' % (FRAMES + 2)


@pytest.mark.parametrize('layout', [False, True])
@pytest.mark.parametrize('share', [True, False])
def test_a_state_input_and_its_output_share_one_range(tmp_path, share,
                                                      layout):
    """The board binds the pair in place and refuses differing scales; here
    a Mul keeps every sharing rule from joining them, and the largest output
    is a source's last, which no recorded input carries."""
    x = _x()
    x[FRAMES - 1] = x[-1] = 2.0
    result = _run(_artifact(tmp_path, 'gain', x, gain=3.0, layout=layout),
                  bits=(8,), share=share)
    r = result['checks'][0].ranges
    # Behind an Identity the output is the Mul's value under another name.
    tied = 'hg' if layout else 'h_out'
    assert (r.lo['h'], r.hi['h']) == (r.lo[tied], r.hi[tied])
    assert r.scheme['h'] == r.scheme[tied] == 'sym'
    assert result['stream_broken'] is None
    assert result['checks'][0].stream is not None


def test_the_state_comes_from_the_state_handoff_metadata(tmp_path):
    named = _run(_artifact(tmp_path, 'named', _x(), out='h_next',
                           handoff=True), bits=(8,))
    assert named['checks'][0].stream is not None
    assert named['checks'][0].ranges.scheme['h_next'] == 'sym'
    # Without the entry an output that is not <name>_out continues nothing.
    bare = _run(_artifact(tmp_path, 'bare', _x(), out='h_next'), bits=(8,))
    assert bare['checks'][0].stream is None


def test_frames_that_are_not_one_stream_get_no_stream_run(tmp_path):
    x = _x()
    h = _stream(x)
    h[5, 0, 1] += 0.5
    broken = _run(_artifact(tmp_path, 'broken', x, h), bits=(8,))
    assert broken['stream_broken'][:2] == (5, 'h')
    assert broken['checks'][0].stream is None
    assert broken['checks'][0].stream_err is None
    # A recorded state off by float rounding still continues the stream.
    noisy = _run(_artifact(tmp_path, 'noisy', x,
                           _stream(x) * np.float32(1 + 1e-4)), bits=(8,))
    assert noisy['stream_broken'] is None
    part = _run(_artifact(tmp_path, 'pool', x), bits=(8,), frames=[3, 4, 9])
    assert part['checks'][0].stream is None
    assert part['stream_broken'] is None
    assert part['checks'][0].chain.shape == (3, len(part['names']))
    assert part['sources'] == ['3 s0.wav:3', '4 s0.wav:4', '9 s0.wav:9']


def test_the_command_line(tmp_path, capsys):
    _artifact(tmp_path, 'cal', _x())
    _artifact(tmp_path, 'held', _x(seed=2))
    cal, held = str(tmp_path / 'cal.npz'), str(tmp_path / 'held.npz')
    saved = tmp_path / 'out.npz'
    assert qs.main([cal, '--against', held, '--trim', '2', '--trim-only',
                    'y', '--sensitivity', '--save', str(saved)]) == 0
    text = capsys.readouterr().out
    assert 'output z' in text and '16-bit trimmed' in text
    assert 'stream' in text and 'y ' in text.split('trimmed ranges')[1]
    assert 'error RMS per frame' in text and 'largest error' in text
    data = np.load(saved)
    assert data['16bit_chain'].shape == (2 * FRAMES, len(data['names']))
    assert data['16bit_err'].shape == data['16bit_chain'].shape
    assert '8bit_trimmed_stream' in data and '8bit_trimmed_stream_err' in data
    assert 'quantised alone (16-bit)' in text
    groups = json.loads(str(data['sensitivity_groups']))
    assert data['sensitivity_err'].shape == (len(groups), 2 * FRAMES)
    assert int(data['sensitivity_bits']) == 16
    for argv in ([cal, '--trim-only', 'y'], [cal, '--trim', '60'],
                 [cal, '--trim', '1', '--trim-only', 'nothing'],
                 [cal, '--frames', '0:999']):
        with pytest.raises(SystemExit) as stop:
            qs.main(argv)
        assert stop.value.code == 2


@pytest.mark.parametrize('kind', ['asym', 'sym', 'pow2'])
def test_the_grid_levels_are_the_values_quantize_reaches(kind):
    lo, hi = ca.grid_range(-0.7, 1.3, kind)
    step, low, high = qs.grid_levels(lo, hi, kind, 8)
    far = ca.quantize(np.array([-50.0, 50.0]), lo, hi, 8, kind)
    np.testing.assert_allclose(far, [low * step, high * step])
    # Rounding passes the top level only half a step above it.
    edge = np.array([(high + 0.49) * step, (high + 0.51) * step])
    np.testing.assert_allclose(ca.quantize(edge, lo, hi, 8, kind),
                               [high * step, high * step])
    assert ca.quantize(np.array([(high - 0.51) * step]), lo, hi, 8,
                       kind)[0] < high * step


def test_a_pow2_state_group_stays_pow2(tmp_path):
    art = _artifact(tmp_path, 'pool', _x())
    shared = _run(art, bits=(8,), scheme='pow2')['checks'][0].ranges
    alone = _run(art, bits=(8,), scheme='pow2', share=False)['checks'][0]
    for name in ('h', 'tail', 'xb', 'h_out'):
        assert shared.scheme[name] == 'pow2'
    # Alone, the state pair still shares one grid, pow2 from the input.
    assert alone.ranges.scheme['h'] == alone.ranges.scheme['h_out'] == 'pow2'
    assert alone.ranges.scheme['xb'] == 'asym'


def _single(tmp_path, nodes, out='y', outputs=None, opset=17, x=None):
    x = _x() if x is None else x
    write_calibration_artifact(tmp_path / 'one.npz', {'x': x},
                               {'frames': len(x)}, 'npz')
    f = TensorProto.FLOAT
    graph = helper.make_graph(
        nodes, 'one', [helper.make_tensor_value_info('x', f, [1, 4])],
        outputs or [helper.make_tensor_value_info(out, f, [1, 4])])
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid('', opset)])
    model.ir_version = 8 if opset >= 11 else 5
    onnx.save(model, str(tmp_path / 'one.onnx'))
    return ca.load_artifact(str(tmp_path / 'one.npz'))


def _const(name, value):
    return helper.make_node('Constant', [], [name],
                            value=numpy_helper.from_array(np.asarray(value)))


def test_an_empty_tensor_is_not_followed(tmp_path):
    """An empty Slice output has no value to quantise or measure."""
    const = [_const(name, np.array([v], dtype=np.int64))
             for name, v in (('z0', 0), ('ax', 1))]
    art = _single(tmp_path, const + [
        helper.make_node('Slice', ['x', 'z0', 'z0', 'ax'], ['e']),
        helper.make_node('Relu', ['x'], ['r']),
        helper.make_node('Concat', ['r', 'e'], ['y'], axis=1)])
    result = _run(art, bits=(8,))
    assert 'e' not in result['names'] and 'y' in result['names']
    assert result['checks'][0].chain.min() > 0.99


def test_a_head_behind_a_layout_operator_and_a_graph_without_state(tmp_path,
                                                                   capsys):
    art = _single(tmp_path, [helper.make_node('Relu', ['x'], ['y']),
                             helper.make_node('Identity', ['y'], ['out'])],
                  out='out')
    result = _run(art, bits=(8,))
    assert result['head'] == 'y' and not result['stateful']
    assert result['checks'][0].stream is None
    qs.print_report(result)
    assert 'the graph has no state input' in capsys.readouterr().out


def test_graphs_the_copy_cannot_hold_are_refused(tmp_path):
    half = _single(tmp_path, [
        helper.make_node('Cast', ['x'], ['wide'], to=TensorProto.DOUBLE),
        helper.make_node('Cast', ['wide'], ['y'], to=TensorProto.FLOAT)])
    with pytest.raises(ValueError, match='float32 tensors only: wide'):
        _run(half, bits=(8,))
    old = onnx.load(str(tmp_path / 'one.onnx'))
    old.opset_import[0].version = 10
    with pytest.raises(ValueError, match='opset 11'):
        qs.quantised_graph(old, None, [], 8)


SLOPES = np.array([2.0 ** -10, 0.25, 0.25, 0.25])
CONV_BIAS = np.array([-100.0, 0.0, 0.0, 0.0])


def _conv_prelu():
    """y = PRelu(Conv(x)) with an identity 1x1 conv: channel 0 sits near -100,
    which the PReLU scales to about -0.1, so the conv output's range is
    about 50 times the activation output's."""
    f32 = np.float32
    return [
        _const('shape3', np.array([1, 4, 1], dtype=np.int64)),
        _const('shape2', np.array([1, 4], dtype=np.int64)),
        _const('w', np.eye(4, dtype=f32).reshape(4, 4, 1)),
        _const('b', CONV_BIAS.astype(f32)),
        _const('slope', SLOPES.astype(f32).reshape(4, 1)),
        helper.make_node('Reshape', ['x', 'shape3'], ['x3']),
        helper.make_node('Conv', ['x3', 'w', 'b'], ['c']),
        helper.make_node('PRelu', ['c', 'slope'], ['a']),
        helper.make_node('Reshape', ['a', 'shape2'], ['y'])]


def test_only_an_output_its_activation_alone_reads_is_fused():
    conv = [helper.make_node('Conv', ['x3', 'w'], [name])
            for name in ('c', 'c2', 'c3', 'c4', 'c5', 'c6')]
    nodes = conv + [
        helper.make_node('PRelu', ['c', 'slope'], ['a']),
        # A second reader.
        helper.make_node('Relu', ['c2'], ['r2']),
        helper.make_node('Add', ['c2', 'r2'], ['s2']),
        # A layout operator in between (the activation reads the Reshape).
        helper.make_node('Reshape', ['c3', 'shape3'], ['c3r']),
        helper.make_node('Relu', ['c3r'], ['r3']),
        # A graph output.
        helper.make_node('Relu', ['c4'], ['r4']),
        # An activation not in the set.
        helper.make_node('Elu', ['c5'], ['e5']),
        # Read as the slope, not the data.
        helper.make_node('PRelu', ['x3', 'c6'], ['p6']),
        helper.make_node('Gemm', ['x', 'wt'], ['g']),
        helper.make_node('LeakyRelu', ['g'], ['l']),
        helper.make_node('ConvTranspose', ['x3', 'w'], ['t']),
        helper.make_node('Relu', ['t'], ['tr']),
        helper.make_node('Conv', ['x3', 'w'], ['c7']),
        helper.make_node('Clip', ['c7', 'lo', 'hi'], ['k7']),
        # Not one of the producers.
        helper.make_node('MatMul', ['x', 'wt'], ['m']),
        helper.make_node('Relu', ['m'], ['mr'])]
    f = TensorProto.FLOAT
    model = helper.make_model(helper.make_graph(
        nodes, 'fuse', [helper.make_tensor_value_info('x', f, [1, 4])],
        [helper.make_tensor_value_info(name, f, None)
         for name in ('a', 's2', 'r3', 'c4', 'r4', 'e5', 'p6', 'l', 'tr',
                      'k7', 'mr')]))
    assert qs.fused_outputs(model, qs.FUSE_OPS) == {
        'c': 'a', 'g': 'l', 't': 'tr', 'c7': 'k7'}
    assert qs.fused_outputs(model, ('Elu',)) == {'c5': 'e5'}


def test_a_fused_conv_output_is_not_quantised(tmp_path):
    art = _single(tmp_path, _conv_prelu())
    plain = _run(art, bits=(16,))
    fused = _run(art, bits=(16,), fuse=qs.FUSE_OPS, sensitivity=True)
    assert 'c' in plain['names'] and plain['fused'] is None
    assert fused['fused'] == {'c': 'a'} and 'c' not in fused['names']
    assert fused['head'] == 'a' and len(fused['ops']) == len(fused['names'])
    check = fused['checks'][0]
    r = check.ranges
    assert not any('c' in group for group in fused['sensitivity']['groups'])

    def frame_rms(value):
        return np.sqrt((value ** 2).reshape(len(value), -1).mean(axis=1))

    # In float32 as the graph computes (identity weights, power-of-two
    # slopes), so no value rounds to another level than the copy's.
    def prelu(value):
        c = value + CONV_BIAS.astype(np.float32)
        return np.where(c > 0, c, SLOPES.astype(np.float32) * c)

    def fake_quant(value, name):
        step, low, high = qs.grid_levels(r.lo[name], r.hi[name],
                                         r.scheme[name], 16)
        step = np.float32(step)
        return np.clip(np.round(value / step), low, high).astype(
            np.float32) * step

    # Fused, the activation reads the conv of the quantised input unrounded.
    x = art.arrays['x'][:, 0]
    a = prelu(x)
    aq = fake_quant(prelu(fake_quant(x, 'x')), 'a')
    col = _col(fused, 'a')
    np.testing.assert_allclose(
        check.err[:, col], frame_rms(aq.astype(np.float64) - a), rtol=1e-6)
    # Unfused, the conv output's grid (about -101..2) costs the activation
    # far more; the activation's own grid is the same.
    plain_check, pcol = plain['checks'][0], _col(plain, 'a')
    assert plain_check.ranges.lo['c'] < -99
    assert np.median(plain_check.err[:, pcol]) > 10 * np.median(
        check.err[:, col])
    np.testing.assert_array_equal(plain_check.own[:, pcol],
                                  check.own[:, col])
    with pytest.raises(ValueError, match='not fused'):
        _run(art, bits=(16,), fuse=qs.FUSE_OPS, trim=1.0, trim_only={'c'})


def test_fuse_on_the_command_line(tmp_path, capsys):
    _single(tmp_path, _conv_prelu())
    art, saved = str(tmp_path / 'one.npz'), tmp_path / 'out.npz'
    assert qs.main([art, '--fuse', '--save', str(saved)]) == 0
    text = capsys.readouterr().out
    assert '1 outputs run fused' in text and '  c -> a' in text
    assert np.load(saved)['fused'].tolist() == [['c', 'a']]
    assert qs.main([art, '--fuse', '--fuse-ops', 'Elu']) == 0
    assert '0 outputs run fused' in capsys.readouterr().out
    assert qs.main([art, '--fuse', '--fuse-ops', 'Relu, PRelu']) == 0
    assert '1 outputs run fused' in capsys.readouterr().out
    for argv in ([art, '--fuse-ops', 'Relu'],
                 [art, '--fuse', '--fuse-ops', 'Conv'],
                 [art, '--fuse', '--fuse-ops', 'Softmax'],
                 [art, '--fuse', '--fuse-ops', ',']):
        with pytest.raises(SystemExit) as stop:
            qs.main(argv)
        assert stop.value.code == 2


def test_channels_tell_a_few_large_channels_from_large_frames(tmp_path,
                                                              capsys):
    x = _x()
    rng = np.random.default_rng(5)
    x[:, 0, 2] = 100 + rng.standard_normal(len(x))   # large on every frame
    x[17, 0, 0] = 500.0                              # large on one frame
    art = _single(tmp_path, [helper.make_node('Relu', ['x'], ['y'])], x=x)
    result = _run(art, bits=(16,), channels=['x', 'y'])
    flat = x[:, 0].astype(np.float64)
    peak, square = result['channels']['x']
    np.testing.assert_array_equal(peak, np.abs(flat))
    np.testing.assert_allclose(square, flat ** 2)
    np.testing.assert_array_equal(result['channels']['y'][0],
                                  np.maximum(flat, 0))
    qs.print_report(result)
    text = capsys.readouterr().out.split('channels of x ')[1].split(
        'channels of y ')[0]
    rows = [line.split() for line in text.splitlines()[2:6]]
    # Channel 0 sets the range on one frame; channel 2 passes the median
    # channel max on every frame.
    assert rows[0][:2] == ['0', '500'] and rows[0][4:] == ['1', '17']
    assert rows[1][0] == '2' and rows[1][4] == str(len(x))
    # A one-element channel's frame RMS is its |value|: channel 0 is small
    # on a typical frame.
    assert rows[0][2] == '%.4g' % np.median(np.abs(flat[:, 0]))
    ranked = np.sort(np.abs(flat).max(axis=0))[::-1]
    assert 'n=1 %.4g (%.3gx smaller)' % (ranked[1], ranked[0] / ranked[1]) \
        in text


def test_channels_on_some_frames_with_dead_and_broken_channels(tmp_path,
                                                                capsys):
    """Over --frames only; the median leaves out a channel that stays at
    zero; a channel with a NaN is listed first."""
    x = _x()
    x[:, 0, 1] = 0.0
    art = _single(tmp_path, [helper.make_node('Relu', ['x'], ['y'])], x=x)
    result = _run(art, bits=(16,), frames=[3, 17, 20], channels=['x'])
    peak, _ = result['channels']['x']
    np.testing.assert_array_equal(peak, np.abs(x[[3, 17, 20], 0]))
    qs.print_report(result)
    text = capsys.readouterr().out.split('channels of x ')[1]
    live = np.abs(x[[3, 17, 20], 0]).max(axis=0)[[0, 2, 3]]
    assert 'over the 3 checked frames' in text
    assert 'frames > %.3g' % np.median(live) in text
    result['channels']['x'][0][1, 3] = np.nan
    qs.print_report(result)
    rows = capsys.readouterr().out.split('channels of x ')[1].splitlines()
    assert rows[2].split()[:2] == ['3', 'nan']


def test_channels_show_the_tensors_sharing_the_range(tmp_path, capsys):
    x = _x()
    result = _run(_artifact(tmp_path, 'pool', x), bits=(8,),
                  channels=['small'])
    big = LARGE * np.maximum(x.astype(np.float64), 0)
    lo, hi = result['extent']['big']
    assert lo == 0 and hi == pytest.approx(big.max(), rel=1e-6)
    qs.print_report(result)
    shared = next(line for line in capsys.readouterr().out.splitlines()
                  if 'the range it shares' in line)
    assert 'big %.4g..%.4g' % (lo, hi) in shared and 'cat ' in shared


def test_channels_are_axis_1(tmp_path):
    art = _single(tmp_path, [
        _const('square', np.array([2, 2], dtype=np.int64)),
        helper.make_node('Reshape', ['x', 'square'], ['v']),
        helper.make_node('Relu', ['v'], ['y'])],
        outputs=[helper.make_tensor_value_info('y', TensorProto.FLOAT,
                                               [2, 2])])
    peak, _ = _run(art, bits=(8,), channels=['y'])['channels']['y']
    y = np.maximum(art.arrays['x'].reshape(-1, 2, 2), 0)
    np.testing.assert_array_equal(peak, y.max(axis=1))


def test_channels_need_a_quantised_tensor_with_an_axis_1(tmp_path):
    art = _single(tmp_path, _conv_prelu())
    with pytest.raises(ValueError, match='no quantised tensor.*: nothing'):
        _run(art, bits=(8,), channels=['nothing'])
    with pytest.raises(ValueError, match='no quantised tensor.*: c$'):
        _run(art, bits=(8,), fuse=qs.FUSE_OPS, channels=['c'])
    flat = _single(tmp_path, [
        _const('four', np.array([4], dtype=np.int64)),
        helper.make_node('Reshape', ['x', 'four'], ['v']),
        helper.make_node('Relu', ['v'], ['y'])],
        outputs=[helper.make_tensor_value_info('y', TensorProto.FLOAT, [4])])
    with pytest.raises(ValueError, match='y has no axis 1'):
        _run(flat, bits=(8,), channels=['y'])


def test_channels_on_the_command_line(tmp_path, capsys):
    _single(tmp_path, [helper.make_node('Relu', ['x'], ['y'])])
    art, saved = str(tmp_path / 'one.npz'), tmp_path / 'out.npz'
    assert qs.main([art, '--channels', 'x,y', '--save', str(saved)]) == 0
    text = capsys.readouterr().out
    assert 'channels of x (input; axis 1, 4 channels)' in text
    data = np.load(saved)
    assert data['channel_tensors'].tolist() == ['x', 'y']
    assert data['channel_peak_1'].shape == data['channel_ms_1'].shape == (
        2 * FRAMES, 4)
    for argv in ([art, '--channels', 'nothing'], [art, '--channels', ' , '],
                 [art, '--trim', '1', '--trim-only', ',']):
        with pytest.raises(SystemExit) as stop:
            qs.main(argv)
        assert stop.value.code == 2


def _spike_graph():
    """a = 3x, b = Relu(a), d = Relu(x - 10) (zero but on a frame past 10),
    y = b + d."""
    return [
        _const('three', np.float32(3.0)),
        _const('minus10', np.float32(-10.0)),
        helper.make_node('Mul', ['x', 'three'], ['a']),
        helper.make_node('Relu', ['a'], ['b']),
        helper.make_node('Add', ['x', 'minus10'], ['c']),
        helper.make_node('Relu', ['c'], ['d']),
        helper.make_node('Add', ['b', 'd'], ['y'])]


def test_spikes_list_the_tensors_an_event_reaches_in_graph_order(tmp_path,
                                                                 capsys):
    x = _x()
    x[17, 0, 1] = 500.0     # an input event
    x[20, 0, 2] = 10.5      # d leaves zero while c, which it reads, does not
    x[25, 0, 3] = 10.000001  # d leaves zero by less than one grid step
    art = _single(tmp_path, _spike_graph(), x=x)
    result = _run(art, bits=(16,), spikes=[5, 17, 20, 25])
    assert result['inputs'] + result['names'] == ['x', 'a', 'b', 'c', 'd',
                                                  'y']
    peak = result['spikes']['peak']
    flat = x[:, 0].astype(np.float64)
    np.testing.assert_allclose(peak[:, 0], np.abs(flat).max(axis=1))
    np.testing.assert_allclose(peak[:, 1], 3 * np.abs(flat).max(axis=1),
                               rtol=1e-6)
    np.testing.assert_allclose(peak[:, 4], np.maximum(flat - 10, 0).max(
        axis=1), rtol=1e-6)
    qs.print_report(result)
    text = capsys.readouterr().out.split('spikes: ')[1]
    assert '  frame 5: 0 tensors' in text
    rows = [line.split() for line in
            text.split('  frame 17: 6 tensors')[1].splitlines()[2:8]]
    assert [row[0] for row in rows] == ['x', 'a', 'b', 'c', 'd', 'y']
    # Each row's peak, median and ratio, from the float64 values.
    want = {'x': np.abs(flat), 'a': np.abs(3 * flat),
            'b': np.maximum(3 * flat, 0), 'c': np.abs(flat - 10),
            'd': np.maximum(flat - 10, 0)}
    want['y'] = want['b'] + want['d']
    for row in rows:
        frame_peak = want[row[0]].max(axis=1)
        median = np.median(frame_peak)
        assert np.isclose(float(row[2]), frame_peak[17], rtol=1e-3)
        assert np.isclose(float(row[3]), median, rtol=1e-3, atol=1e-9)
        times = row[4][:-1]
        if median == 0:     # d is zero on its median frame
            assert times == 'inf'
        else:
            # Printed to 3 significant digits.
            assert np.isclose(float(times), frame_peak[17] / median,
                              rtol=5e-3)
    # The input starts it; every other tensor reads a listed one.
    assert rows[0][1] == 'input' and rows[0][-1] == 'start'
    assert all(len(row) == 5 for row in rows[1:])
    # On frame 20 d starts again: c, which it reads, is ordinary there.
    late = {row[0]: row for row in (line.split() for line in text.split(
        '  frame 20: ')[1].splitlines()[2:])
            if row and row[0] in want}
    assert 'c' not in late and late['d'][-1] == 'start'
    assert late['x'][-1] == 'start' and 'start' not in late['y']
    assert 0 < np.maximum(flat[25] - 10, 0).max()
    tiny = text.split('  frame 25: ')[1].split('own above chain')[0]
    assert '\n    d ' not in tiny and '\n    x ' in tiny
    # Past --top, a start is still shown.
    qs.print_report(result, top=1)
    late = capsys.readouterr().out.split('  frame 20: ')[1].split(
        '  frame 25: ')[0].splitlines()
    assert [line.split()[0] for line in late[2:4]] == ['x', 'd']
    assert late[3].split()[-1] == 'start' and late[4].startswith(
        '    ... and')
    # A higher ratio leaves the tensors that are zero on their median frame,
    # and a non-finite peak counts as one, also on a tensor non-finite on
    # most frames.
    peak[5, 1] = np.nan
    qs.print_report(result, spike_ratio=1e6)
    text = capsys.readouterr().out.split('spikes: ')[1]
    assert '  frame 17: 1 tensors' in text and '  frame 5: 1 tensors' in text
    peak[:, 2] = np.nan
    qs.print_report(result, spike_ratio=1e6)
    assert '  frame 17: 2 tensors' in capsys.readouterr().out


def test_a_fused_conv_passes_its_input_on_to_the_start_mark(tmp_path,
                                                            capsys):
    """The activation of a fused conv reads what the conv reads."""
    x = _x()
    x[17, 0, 1] = 500.0
    art = _single(tmp_path, _conv_prelu(), x=x)
    result = _run(art, bits=(16,), fuse=qs.FUSE_OPS, spikes=[17])
    assert result['spikes']['reads']['a'] == ['x']
    qs.print_report(result)
    rows = [line.split() for line in capsys.readouterr().out.split(
        '  frame 17: ')[1].splitlines()[2:]]
    marks = {row[0]: row[-1] for row in rows if row and row[0] in ('x', 'a')}
    assert marks['x'] == 'start' and marks['a'] != 'start'


def test_spikes_name_the_output_a_state_input_holds(tmp_path, capsys):
    x = _x()
    x[9] = 100.0            # h holds its mean on frame 10
    art = _artifact(tmp_path, 'pool', x)
    result = _run(art, bits=(16,), spikes=[10])
    qs.print_report(result)
    text = capsys.readouterr().out.split('spikes: ')[1]
    line = next(row for row in text.splitlines() if row.split()[:1] == ['h'])
    assert line.endswith('start (holds h_out of the frame before)')
    assert 'not one stream per source' not in text
    # A part of whole recordings is still one stream; a selection is not.
    part = _run(art, bits=(16,), frames=list(range(5, 15)), spikes=[10])
    qs.print_report(part)
    assert 'not one stream per source' not in capsys.readouterr().out
    art.report['selection'] = {'kept_frames': len(x)}
    picked = _run(art, bits=(16,), spikes=[10])
    qs.print_report(picked)
    assert 'not one stream per source' in capsys.readouterr().out


def test_a_tensor_reading_an_untraced_input_is_not_a_start(tmp_path,
                                                           capsys):
    """g stays float (no PTQ), so it is not traced: r, which reads it, may
    be driven by it and is not marked."""
    x = _x()
    g = np.zeros_like(x)
    g[17] = 300.0
    write_calibration_artifact(
        tmp_path / 'g.npz', {'x': x, 'g': g},
        {'frames': len(x), 'state_precision_policy': {'g': 'float32'}},
        'npz')
    f = TensorProto.FLOAT
    _save([helper.make_node('Add', ['x', 'g'], ['r']),
           helper.make_node('Relu', ['r'], ['y'])],
          [helper.make_tensor_value_info(name, f, [1, 4])
           for name in ('x', 'g')],
          [helper.make_tensor_value_info('y', f, [1, 4])], [],
          tmp_path / 'g.onnx')
    art = ca.load_artifact(str(tmp_path / 'g.npz'))
    result = _run(art, bits=(16,), spikes=[17])
    assert result['inputs'] == ['x']
    qs.print_report(result)
    text = capsys.readouterr().out.split('  frame 17: ')[1]
    assert text.startswith('2 tensors, 0 marked start')


def test_spikes_need_checked_frames(tmp_path, capsys):
    x = _x()
    x[17, 0, 1] = 500.0
    art = _single(tmp_path, _spike_graph(), x=x)
    with pytest.raises(ValueError, match='not checked.*: 17'):
        _run(art, bits=(8,), frames=[3, 4], spikes=[3, 17])
    # Among --frames, a frame is found by its number.
    part = _run(art, bits=(8,), frames=list(range(10, 40)), spikes=[17])
    assert part['spikes']['rows'].tolist() == [7]
    qs.print_report(part)
    assert '  frame 17: 6 tensors' in capsys.readouterr().out


def test_spikes_on_the_command_line(tmp_path, capsys):
    x = _x()
    x[17, 0, 1] = 500.0
    _single(tmp_path, _spike_graph(), x=x)
    path, saved = str(tmp_path / 'one.npz'), tmp_path / 'out.npz'
    assert qs.main([path, '--spikes', '16:18', '--spike-ratio', '20',
                    '--save', str(saved)]) == 0
    text = capsys.readouterr().out
    assert 'step and 20x that of' in text and '  frame 17: 6 tensors' in text
    data = np.load(saved)
    assert data['peak'].shape == (2 * FRAMES, 6)
    assert data['peak_tensors'].tolist() == ['x', 'a', 'b', 'c', 'd', 'y']
    with pytest.raises(SystemExit) as stop:
        qs.main([path, '--spikes', '0:999'])
    assert stop.value.code == 2
    assert '--spikes must lie in 0..%d' % (2 * FRAMES - 1) in \
        capsys.readouterr().err
    for argv in ([path, '--spikes', ''], [path, '--spikes', '3',
                                          '--spike-ratio', 'nan'],
                 [path, '--spikes', '3', '--spike-ratio', '0']):
        with pytest.raises(SystemExit) as stop:
            qs.main(argv)
        assert stop.value.code == 2
