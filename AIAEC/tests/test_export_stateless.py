"""Explicit-state accelerator boundary tests for AIAEC candidates."""

import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

from AIAEC.aiaec_common import SignalGrid, log_power_feature
from AIAEC.Align_CRUSE import AlignCRUSE
from AIAEC.CAGCRN import CAGCRN
from AIAEC.DeepVQE_S import DeepVQES
from AIAEC._streaming_export import (
    DeepVqeHostTail,
    StatelessOneFrameAIAEC,
    _deepvqe_c_descriptor,
    _build,
    host_signal_inputs,
    requires_contiguous_calibration,
    state_precision_policy,
)
from AIAEC._streaming_calibration import (
    ALL_MODEL_NAMES as CALIBRATION_MODEL_NAMES,
    far_mode_provenance,
)
from AIAEC.training_common import DEPLOYED_FAR_INPUT_MODE


GRID = SignalGrid(16000, 512, 512, 256)


def _batch1(path):
    """The batch-1 cleanup is a separate step run on the exported file."""
    import onnx
    import onnx_batch1_optimizer as b1

    graph = onnx.load(path)
    b1.optimize_batch1(graph, verify=True)
    onnx.save(graph, path)


def test_export_log_power_matches_training_floor_semantics():
    """The exported graph must use the model's clamp, not add an epsilon."""
    complex_spec = torch.tensor(
        [[[0.0 + 0.0j, 1.0e-8 + 0.0j, 1.0e-5 + 2.0e-5j]]],
        dtype=torch.complex64,
    )
    ri_spec = torch.view_as_real(complex_spec)
    torch.testing.assert_close(
        StatelessOneFrameAIAEC._log_power(ri_spec),
        log_power_feature(complex_spec),
        rtol=0.0,
        atol=0.0,
    )


def _host_tail(name, wrapper):
    """What turns the graph's head into the learned output: DeepVQE-S's
    host ccm_up conv, nothing for the others."""
    if name != 'DeepVQE_S':
        return lambda head: head
    return DeepVqeHostTail(wrapper.host_tail_weight,
                           wrapper.model.grid.n_freqs).step


def _learned_output(name, output):
    if name == 'Align_CRUSE':
        return output.mask
    if name == 'DeepVQE_S':
        taps = output.auxiliary['ccm_taps']
        return torch.stack((taps.real, taps.imag), dim=-1).flatten(start_dim=3)
    if name == 'CAGCRN':
        return output.mask.permute(0, 2, 3, 1)
    raise AssertionError(name)


@pytest.mark.parametrize('name,factory', (
    ('Align_CRUSE', lambda: AlignCRUSE(GRID)),
    ('DeepVQE_S', lambda: DeepVQES(GRID)),
    ('CAGCRN', lambda: CAGCRN(GRID)),
))
def test_external_state_round_trip_matches_streaming_reference(name, factory):
    torch.manual_seed(81)
    model = factory().eval()
    wrapper, dummy, input_names, output_names, split = _build(name, model)
    assert len(input_names) == len(dummy)
    external_state = dummy[split.signal_inputs:]
    reference_state = model.create_stream_state()
    tail = _host_tail(name, wrapper)
    observed_nonzero_state = False
    with torch.no_grad():
        for _ in range(6):
            # RAW spectra [1,1,F,2]; the graph's own inputs are whatever the
            # host front end leaves for this model.
            primary_ri = torch.randn(1, 1, model.grid.n_freqs, 2)
            far_ri = torch.randn(1, 1, model.grid.n_freqs, 2)
            actual = wrapper(*host_signal_inputs(
                name, model, (primary_ri, far_ri)), *external_state)
            reference = model.forward_stream(
                torch.complex(primary_ri[..., 0], primary_ri[..., 1]),
                torch.complex(far_ri[..., 0], far_ri[..., 1]),
                reference_state,
            )
            torch.testing.assert_close(
                tail(actual[0]), _learned_output(name, reference),
                rtol=1e-5, atol=2e-6,
            )
            external_state = actual[split.head_outputs:]
            observed_nonzero_state |= any(
                value.dtype.is_floating_point
                and bool(torch.count_nonzero(value))
                for value in external_state
            )
    assert len(output_names) == len(actual)
    assert observed_nonzero_state


def test_deepvqe_head_is_the_ccm_up_input_and_the_host_gives_the_taps():
    """The graph stops before ccm_up; the host's conv (three-vector map
    folded in), shuffle and crop give the model's taps, frame after frame
    past the conv's window, and an N-frame call gives N one-frame calls."""
    torch.manual_seed(91)
    model = DeepVQES(GRID).eval()
    wrapper, inputs, _names, _outputs, split = _build('DeepVQE_S', model)
    packet, packet_inputs, _, _, _ = _build('DeepVQE_S', model, 4)
    reference_state = model.create_stream_state()
    tail = DeepVqeHostTail(wrapper.host_tail_weight, GRID.n_freqs)
    packet_tail = DeepVqeHostTail(packet.host_tail_weight, GRID.n_freqs)
    state = inputs[split.signal_inputs:]
    packet_state = packet_inputs[split.signal_inputs:]
    raw = torch.randn(2, 8, 1, GRID.n_freqs, 2)
    heads, taps = [], []
    with torch.no_grad():
        for t in range(8):
            frame = (raw[0, t:t + 1], raw[1, t:t + 1])
            signals = host_signal_inputs('DeepVQE_S', model, frame)
            out = wrapper(*signals, *state)
            state = out[split.head_outputs:]
            assert out[0].shape == (1, 32, 1, (GRID.n_freqs + 1) // 2)
            heads.append(out[0])
            taps.append(tail.step(out[0]))
            reference = model.forward_stream(
                torch.complex(frame[0][..., 0], frame[0][..., 1]),
                torch.complex(frame[1][..., 0], frame[1][..., 1]),
                reference_state)
            # Folding changes only float rounding, never the tap order.
            torch.testing.assert_close(
                taps[-1], _learned_output('DeepVQE_S', reference),
                rtol=0.0, atol=2e-6)
        for start in (0, 4):
            frames = (raw[0, start:start + 4, 0].reshape(1, 4, GRID.n_freqs, 2),
                      raw[1, start:start + 4, 0].reshape(1, 4, GRID.n_freqs, 2))
            signals = host_signal_inputs('DeepVQE_S', model, frames)
            out = packet(*signals, *packet_state)
            packet_state = out[split.head_outputs:]
            torch.testing.assert_close(
                out[0], torch.cat(heads[start:start + 4], dim=2),
                rtol=0.0, atol=2e-6)
            torch.testing.assert_close(
                packet_tail.step(out[0]),
                torch.cat(taps[start:start + 4], dim=1), rtol=0.0, atol=2e-6)
    # The wrapper must not have touched the model's own conv.
    assert model.ccm_up.conv.conv.weight.shape[0] == 54
    assert tuple(wrapper.host_tail_weight.shape) == (36, 32, 4, 3)


def test_deepvqe_graph_ends_in_the_add_before_ccm_up(tmp_path):
    """The head is the sum of the up1 path and the skip1 conv: the graph has
    no node after it, and no CCM conv."""
    onnx = pytest.importorskip('onnx')
    from AIAEC._streaming_export import optimize_graph_file

    torch.manual_seed(92)
    wrapper, inputs, names, outputs, _split = _build(
        'DeepVQE_S', DeepVQES(GRID).eval())
    path = str(tmp_path / 'deepvqe_s.onnx')
    torch.onnx.export(wrapper, inputs, path, input_names=names,
                      output_names=outputs, opset_version=17,
                      do_constant_folding=True)
    optimize_graph_file(path)
    _batch1(path)
    graph = onnx.load(path).graph
    producer = {out: node for node in graph.node for out in node.output}
    head = producer[graph.output[0].name]
    assert head.op_type == 'Add'
    assert 'Conv' in {producer[name].op_type for name in head.input
                      if name in producer}
    readers = [node for node in graph.node if graph.output[0].name in node.input]
    assert readers == []
    # No conv writes the 36 folded CCM channels any more.
    shapes = {init.name: tuple(init.dims) for init in graph.initializer}
    assert all(shapes.get(node.input[1], (0,))[0] != 36
               for node in graph.node if node.op_type == 'Conv')


def test_deepvqe_host_front_end_is_the_models_own_compression():
    """The host feeds the graph exactly what the model compresses itself."""
    from AIAEC.aiaec_common import compressed_ri_feature

    torch.manual_seed(93)
    model = DeepVQES(GRID).eval()
    raw = torch.randn(1, 1, GRID.n_freqs, 2)
    complex_spec = torch.complex(raw[..., 0], raw[..., 1])
    host, = host_signal_inputs('DeepVQE_S', model, (raw,))
    assert host.shape == (1, 2, 1, GRID.n_freqs)
    torch.testing.assert_close(
        host, compressed_ri_feature(complex_spec, model.compression_exponent),
        rtol=1e-6, atol=1e-7)


def test_deepvqe_graph_starts_at_the_first_conv(tmp_path):
    """No power-law front end left in the graph.

    The compression is a handful of Gather/Mul/Sqrt/Pow ops on 257 values;
    in the graph each is a separate accelerator op, and the negative-exponent
    Pow has an enormous quantization range. The host computes it, so the
    only ops ahead of the first Conv are history Concat/Slice/Pad.
    """
    onnx = pytest.importorskip('onnx')
    from AIAEC._streaming_export import optimize_graph_file

    torch.manual_seed(94)
    wrapper, inputs, names, outputs, _split = _build(
        'DeepVQE_S', DeepVQES(GRID).eval())
    path = str(tmp_path / 'deepvqe_s.onnx')
    torch.onnx.export(wrapper, inputs, path, input_names=names,
                      output_names=outputs, opset_version=17,
                      do_constant_folding=True)
    optimize_graph_file(path)
    _batch1(path)
    graph = onnx.load(path).graph
    nodes = [node for node in graph.node if node.op_type != 'Constant']
    shapes = {value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
              for value in graph.input}
    assert shapes['mic'] == shapes['far'] == (1, 2, 1, GRID.n_freqs)
    first_conv = next(i for i, node in enumerate(nodes)
                      if node.op_type == 'Conv')
    assert {node.op_type for node in nodes[:first_conv]} <= {
        'Concat', 'Slice', 'Pad'}, [n.op_type for n in nodes[:first_conv]]
    assert not {'Sqrt', 'Pow', 'Clip'} & {node.op_type for node in nodes}


def test_deepvqe_frequency_pads_are_conv_attributes_and_replay_exactly(tmp_path):
    """The explicit zero Pads are folded into their Convs: no Pad op left,
    and the optimized graph still reproduces the wrapper."""
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from AIAEC._streaming_export import optimize_graph_file

    torch.manual_seed(95)
    wrapper, inputs, names, outputs, split = _build(
        'DeepVQE_S', DeepVQES(GRID).eval())
    path = str(tmp_path / 'deepvqe_s.onnx')
    torch.onnx.export(wrapper, inputs, path, input_names=names,
                      output_names=outputs, opset_version=17,
                      do_constant_folding=True)
    optimize_graph_file(path)
    _batch1(path)
    graph = onnx.load(path).graph
    assert not [node for node in graph.node if node.op_type == 'Pad']
    padded = [node for node in graph.node if node.op_type == 'Conv' and any(
        a.name == 'pads' and any(a.ints) for a in node.attribute)]
    assert padded
    for node in padded:
        pads = next(list(a.ints) for a in node.attribute if a.name == 'pads')
        assert pads[0] == pads[2] == 0, 'temporal padding appeared'

    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    state = tuple(value.clone() for value in inputs[split.signal_inputs:])
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for _ in range(4):
            signals = tuple(torch.randn(value.shape, generator=generator)
                            for value in inputs[:split.signal_inputs])
            expected = wrapper(*signals, *state)
            actual = session.run(None, {
                name: value.numpy()
                for name, value in zip(names, signals + state)})
            for got, want in zip(actual, expected):
                assert abs(got - want.numpy()).max() <= 3e-5
            state = tuple(expected[split.head_outputs:])


@pytest.mark.parametrize('activation', ['elu', 'relu', 'leaky_relu', 'prelu'])
def test_deepvqe_upsample_norms_fold_into_their_convs(tmp_path, activation):
    """The decoder's BatchNorms (after the sub-pixel shuffle) become conv
    weights and a bias and its activations move onto the conv outputs: no
    BatchNormalization node is left, every activation reads a Conv (a
    converter can fuse the pair), and the result matches the model's own
    streaming reference with NON-trivial statistics and distinct PReLU
    slopes (a default-initialised norm is the identity and one shared slope
    would hide a phase mix-up)."""
    onnx = pytest.importorskip('onnx')
    from AIAEC._streaming_export import optimize_graph_file

    torch.manual_seed(96)
    model = DeepVQES(GRID, activation=activation).eval()
    generator = torch.Generator().manual_seed(3)
    for block in (model.up3, model.up2, model.up1):
        width = block.norm.num_features
        block.norm.weight.data = 0.5 + torch.rand(width, generator=generator)
        block.norm.bias.data = torch.randn(width, generator=generator)
        block.norm.running_mean = torch.randn(width, generator=generator)
        block.norm.running_var = 0.5 + torch.rand(width, generator=generator)
        if activation == 'prelu':
            block.act.weight.data = torch.rand(width, generator=generator)
    original = model.up3.conv.conv.weight.clone()
    slopes = [p.clone() for p in model.up1.act.parameters()]
    wrapper, dummy, names, outputs, split = _build('DeepVQE_S', model)
    assert torch.equal(model.up3.conv.conv.weight, original)
    assert all(torch.equal(a, b)
               for a, b in zip(model.up1.act.parameters(), slopes))

    state = dummy[split.signal_inputs:]
    reference_state = model.create_stream_state()
    tail = _host_tail('DeepVQE_S', wrapper)
    with torch.no_grad():
        for _ in range(6):
            raw = torch.randn(2, 1, 1, GRID.n_freqs, 2)
            actual = wrapper(*host_signal_inputs(
                'DeepVQE_S', model, tuple(raw)), *state)
            reference = model.forward_stream(
                torch.complex(raw[0][..., 0], raw[0][..., 1]),
                torch.complex(raw[1][..., 0], raw[1][..., 1]),
                reference_state)
            torch.testing.assert_close(
                tail(actual[0]), _learned_output('DeepVQE_S', reference),
                rtol=1e-5, atol=5e-6)
            state = actual[split.head_outputs:]

    path = str(tmp_path / 'deepvqe_s.onnx')
    torch.onnx.export(wrapper, dummy, path, input_names=names,
                      output_names=outputs, opset_version=17,
                      do_constant_folding=True)
    optimize_graph_file(path)
    op = {'elu': 'Elu', 'relu': 'Relu', 'leaky_relu': 'LeakyRelu',
          'prelu': 'PRelu'}[activation]
    for cleaned in (False, True):
        if cleaned:
            _batch1(path)
        graph = onnx.load(path).graph
        assert 'BatchNormalization' not in {
            node.op_type for node in graph.node}
        producer = {out: node.op_type for node in graph.node
                    for out in node.output}
        readers = [producer.get(node.input[0]) for node in graph.node
                   if node.op_type == op]
        assert len(readers) == 11 and set(readers) == {'Conv'}


def test_an_upsample_activation_that_is_not_per_element_is_refused():
    from AIAEC._streaming_export import _activation_before_shuffle
    with pytest.raises(ValueError, match='GELU'):
        _activation_before_shuffle(torch.nn.GELU(), 4)
    with pytest.raises(ValueError, match='3 slopes for 4 channels'):
        _activation_before_shuffle(torch.nn.PReLU(3), 4)


def test_align_cruse_frame_index_is_explicit_int64_state():
    model = AlignCRUSE(GRID).eval()
    _wrapper, inputs, names, _outputs, _split = _build('Align_CRUSE', model)
    index = names.index('state_align_frame_index')
    assert inputs[index].dtype == torch.int64
    assert tuple(inputs[index].shape) == (1, 1, 1, 1)


def test_align_cruse_cumulative_state_is_excluded_from_integer_ptq():
    assert state_precision_policy('Align_CRUSE') == {
        'state_align_score_sum': 'float32_no_ptq',
        'state_align_frame_index': 'int64_no_ptq',
    }
    assert state_precision_policy('DeepVQE_S') == {}
    # The same cumulative state drives both calibration rules.
    assert requires_contiguous_calibration('Align_CRUSE')
    assert not requires_contiguous_calibration('DeepVQE_S')


def test_precision_policy_names_are_real_graph_inputs():
    """A policy entry naming a tensor the graph does not have is inert.

    Nothing downstream would fail: the exporter writes the policy into the
    metadata verbatim and the calibration recorder only ever looks entries up
    by an existing tensor name, so a renamed state slot would silently leave
    the accumulator inside integer PTQ.
    """
    model = AlignCRUSE(GRID).eval()
    _wrapper, inputs, names, _outputs, _split = _build('Align_CRUSE', model)
    policy = state_precision_policy('Align_CRUSE')
    assert policy
    assert set(policy) <= set(names)

    # score_sum must be a float32 tensor: the policy claims float32_no_ptq,
    # and that claim is only meaningful if the graph input really is float32.
    score_sum = inputs[names.index('state_align_score_sum')]
    assert score_sum.dtype == torch.float32
    assert policy['state_align_score_sum'] == 'float32_no_ptq'


def test_align_ulcnet_calibration_provenance_matches_deployment_mode():
    assert 'Align_ULCNet' in CALIBRATION_MODEL_NAMES
    assert far_mode_provenance('Align_ULCNet') == (
        'raw_far', 'raw_far'
    )
    assert far_mode_provenance('DeepVQE_S') == (
        'model_native_far', 'model_native_far'
    )
    root = Path(__file__).resolve().parents[1]
    for model_name in CALIBRATION_MODEL_NAMES:
        model_root = root / model_name
        assert (model_root / 'export_onnx.py').is_file(), model_name
        assert (model_root / 'inference.py').is_file(), model_name


@pytest.mark.parametrize('model_name', CALIBRATION_MODEL_NAMES)
def test_calib_subcommand_records_against_its_own_model(
        model_name, monkeypatch):
    """``inference.py calib`` must reach the recorder naming ITS OWN model.

    Driving the real dispatcher rather than searching the file for the call is
    the point: a source-text match is satisfied by a line that never runs, and
    it cannot tell a model wired to a sibling's name from a correct one.
    """
    from AIAEC import _streaming_calibration

    inference = importlib.import_module('AIAEC.%s.inference' % model_name)
    recorded = []
    monkeypatch.setattr(_streaming_calibration, 'main', recorded.append)
    monkeypatch.setattr(
        sys, 'argv', ['inference.py', 'calib', '--checkpoint', 'unused']
    )
    inference.cli()
    assert recorded == [model_name]


def test_calibration_deployment_mode_equals_the_ulcnet_exporter_literal():
    """Two files must name the SAME deployment seam, so compare them directly.

    The calibration report says what deployment will feed the model; the
    ULCNet exporter stamps the value the board compares against. Asserting
    each against its own literal would let them drift apart while both tests
    stayed green.
    """
    from AIAEC.Align_ULCNet.export_onnx import _write_metadata
    from AIAEC.Align_ULCNet.model import AlignULCNet
    from AIAEC.dataset_gen.linear_aec import make_linear_aec_contract

    import tempfile

    model = AlignULCNet(GRID, max_delay_frames=2).eval()
    with tempfile.TemporaryDirectory() as work:
        checkpoint = os.path.join(work, 'ckpt.pt')
        with open(checkpoint, 'wb') as stream:
            stream.write(b'not a real checkpoint, only hashed')
        from AIAEC.Align_ULCNet.export_onnx import (
            AlignUlcnetStreamingExport,
            dummy_inputs,
        )
        wrapper = AlignUlcnetStreamingExport(model).eval()
        inputs = dummy_inputs(2, wrapper.n_freqs, wrapper.ta_bins,
                              wrapper.score_window)
        with torch.no_grad():
            outputs = wrapper(*inputs)
        metadata = _write_metadata(
            os.path.join(work, 'model.onnx'), checkpoint, model,
            {'far_input_mode': 'raw_far',
             'linear_aec': make_linear_aec_contract(
                 GRID.sample_rate).as_dict()},
            inputs, outputs,
        )
    exported = metadata['far_input_mode']
    assert exported == DEPLOYED_FAR_INPUT_MODE
    assert far_mode_provenance('Align_ULCNet')[1] == exported
    # Calibration and deployment both exercise the raw-far seam the checkpoint
    # was trained on; retaining both fields still catches future drift.
    assert far_mode_provenance('Align_ULCNet')[0] == exported


@pytest.mark.parametrize('name,factory', (
    ('Align_CRUSE', lambda: AlignCRUSE(GRID)),
    ('DeepVQE_S', lambda: DeepVQES(GRID)),
    ('CAGCRN', lambda: CAGCRN(GRID)),
))
def test_stateless_graph_really_lowers_to_onnx_and_replays_state(
        name, factory, tmp_path):
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from AIAEC._streaming_export import _verify_onnx

    model = factory().eval()
    wrapper, inputs, input_names, output_names, split = _build(name, model)
    path = os.fspath(tmp_path / (name + '.onnx'))
    torch.onnx.export(
        wrapper,
        inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(path))
    assert _verify_onnx(
        path, wrapper, inputs, input_names, split, steps=3
    ) < 3e-4


@pytest.mark.parametrize('name,factory', (
    ('Align_CRUSE', lambda: AlignCRUSE(GRID)),
    ('DeepVQE_S', lambda: DeepVQES(GRID)),
    ('CAGCRN', lambda: CAGCRN(GRID)),
))
def test_every_state_is_rank_four_and_returns_in_full(name, factory):
    """One rule for the whole boundary: rank 4, and each state comes back
    with exactly its input's shape and dtype, so it can share one address."""
    torch.manual_seed(82)
    model = factory().eval()
    wrapper, inputs, input_names, output_names, split = _build(name, model)
    state = inputs[split.signal_inputs:]
    assert all(value.ndim == 4 for value in state), [
        (n, tuple(v.shape)) for n, v in zip(
            input_names[split.signal_inputs:], state) if v.ndim != 4]
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _ in range(4):
            signals = tuple(torch.randn(v.shape, generator=generator)
                            for v in inputs[:split.signal_inputs])
            outputs = wrapper(*signals, *state)
            state = outputs[split.head_outputs:]
    assert output_names[split.head_outputs:] == tuple(
        n + '_out' for n in input_names[split.signal_inputs:])
    initial = inputs[split.signal_inputs:]
    assert [tuple(v.shape) for v in state] == [tuple(v.shape) for v in initial]
    assert [v.dtype for v in state] == [v.dtype for v in initial]


@pytest.mark.parametrize('name,factory', (
    ('Align_CRUSE', lambda: AlignCRUSE(GRID)),
    ('DeepVQE_S', lambda: DeepVQES(GRID)),
    ('CAGCRN', lambda: CAGCRN(GRID)),
))
def test_exported_graph_satisfies_the_in_place_state_contract(
        name, factory, tmp_path):
    """The file export_graph writes passes the validator it ran, and each
    time-extended state is a Slice-then-Concat window."""
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from types import SimpleNamespace
    from AIAEC._onnx_contract import validate_inplace_state_contract
    from AIAEC._streaming_export import export_graph

    torch.manual_seed(83)
    model = factory().eval()
    built = _build(name, model)
    wrapper, _inputs, input_names, output_names, split = built
    checkpoint = tmp_path / 'ckpt.bin'
    checkpoint.write_bytes(b'hashed only')
    path = str(tmp_path / (name + '.onnx'))
    grid = SimpleNamespace(sr=16000, n_fft=512, win_len=512, hop_len=256)
    metadata = export_graph(grid, built, str(checkpoint), path, 0,
                            verify=True)
    assert metadata['state_binding'] == 'in_place_same_address'
    loaded = onnx.load(path)
    assert validate_inplace_state_contract(
        loaded, input_names[split.signal_inputs:],
        output_names[split.head_outputs:],
        window_drops=wrapper.window_state_drops) == len(
            wrapper.window_state_names)
    assert len(wrapper.window_state_names) >= 4
    producer = {o: n for n in loaded.graph.node for o in n.output}
    for window in wrapper.window_state_names:
        assert producer[window + '_out'].op_type == 'Concat', window


def test_cagcrn_hiddens_stack_on_dim_one_in_slot_order():
    torch.manual_seed(84)
    model = CAGCRN(GRID).eval()
    wrapper, inputs, names, _outputs, split = _build('CAGCRN', model)
    assert names[-1] == 'h_gru'
    reference = model.create_stream_state()
    state = inputs[split.signal_inputs:]
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for _ in range(3):
            raw = torch.randn(2, 1, 1, GRID.n_freqs, 2, generator=generator)
            out = wrapper(*raw, *state)
            model.forward_stream(
                torch.complex(raw[0][..., 0], raw[0][..., 1]),
                torch.complex(raw[1][..., 0], raw[1][..., 1]), reference)
            state = out[split.head_outputs:]
    merged = state[-1]
    # Slots follow the sorted cell names, so the far GRU comes first.
    order = [wrapper.slots[i].path for i in wrapper._gru_slots]
    assert order == ['far_tfgru_time.hidden', 'mic_tfgru_time.hidden']
    first = reference['far_tfgru_time']._hidden
    second = reference['mic_tfgru_time']._hidden
    assert merged.shape == (1, 2, first.shape[1], first.shape[2])
    assert torch.equal(merged[:, 0], first)
    assert torch.equal(merged[:, 1], second)
    assert merged.abs().max() > 0


def test_deepvqe_descriptor_reads_the_rank_four_boundary():
    torch.manual_seed(85)
    model = DeepVQES(GRID, max_delay_seconds=0.5).eval()
    built = _build('DeepVQE_S', model)
    wrapper, inputs, input_names, _outputs, split = built
    with torch.no_grad():
        outputs = wrapper(*inputs)
    descriptor = _deepvqe_c_descriptor(built, outputs)
    shapes = {n: tuple(v.shape) for n, v in zip(input_names, inputs)}
    assert shapes['h_gru'] == (1, 1, 1, 192)
    assert descriptor['gru_layers'] == 1 and descriptor['gru_hidden'] == 192
    assert descriptor['conv_window_frames'] == 4
    assert descriptor['score_window_frames'] == 5
    assert descriptor['delay_depth'] == 32
    assert descriptor['layout_version'] == 5
    assert descriptor['state_tensor_count'] == len(input_names) - 2 == 15
    assert 'state_ccm_up_history' not in input_names
    assert 'conv_history_frames' not in descriptor
