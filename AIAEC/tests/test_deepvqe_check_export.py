"""``AIAEC/DeepVQE_S/check_export.py``: the exported graph against the trained
model on one recording."""

import numpy as np
import pytest
import torch

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

import soundfile as sf  # noqa: E402

from AIAEC.DeepVQE_S import check_export  # noqa: E402

from test_training_options import _export, _option_checkpoint  # noqa: E402


def _recording(tmp_path):
    rng = np.random.default_rng(3)
    far = (0.3 * rng.standard_normal(16000)).astype(np.float32)
    echo = np.convolve(far, np.r_[np.zeros(400), 0.5, 0.2])[:far.size]
    mic = (echo + 0.05 * rng.standard_normal(far.size)).astype(np.float32)
    paths = tmp_path / 'mic.wav', tmp_path / 'far.wav'
    for path, wave in zip(paths, (mic, far)):
        sf.write(path, wave, 16000)
    return [str(path) for path in paths]


def test_the_export_gives_the_trained_model_and_a_changed_weight_does_not(
        tmp_path):
    checkpoint = tmp_path / 'model.pth'
    model, contract = _option_checkpoint('DeepVQE_S', {'activation': 'prelu'},
                                         checkpoint, distinct_prelu=True)
    # Trained-looking norms, so the folded BatchNorm shifts are not zero.
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for block in (model.up3, model.up2, model.up1):
            norm = next(m for m in block.modules()
                        if isinstance(m, torch.nn.BatchNorm2d))
            for value, low, high in ((norm.running_mean, -1.0, 1.0),
                                     (norm.running_var, 0.5, 2.0),
                                     (norm.weight, 0.5, 1.5),
                                     (norm.bias, -0.5, 0.5)):
                value.copy_(low + (high - low) * torch.rand(
                    value.shape, generator=generator))
    torch.save({'contract': contract, 'state_dict': model.state_dict()},
               checkpoint)
    graph = str(tmp_path / 'model.onnx')
    _export('DeepVQE_S', model, checkpoint, graph, 1, verify=False)
    mic, far = _recording(tmp_path)
    result = check_export.compare(str(checkpoint), graph, mic, far, 30)
    assert result['frames'] == 30 and result['same_checkpoint']
    assert check_export.within_rounding(result)
    # A checkpoint whose ccm_up conv differs from the graph's: the streaming
    # and training forwards still agree, the graph does not.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    key = next(name for name in saved['state_dict']
               if name.startswith('ccm_up.') and name.endswith('weight'))
    saved['state_dict'][key] = saved['state_dict'][key] * 1.1
    changed = tmp_path / 'changed.pth'
    torch.save(saved, changed)
    result = check_export.compare(str(changed), graph, mic, far, 30)
    assert not result['same_checkpoint']
    assert not check_export.within_rounding(result)
    rows = result['rows']
    assert rows['A_taps']['whole_db'] < -100
    assert rows['B_taps']['whole_db'] > -40
    assert rows['C_enhanced']['whole_db'] > -60
    # A graph of two frames per call is refused.
    packet = str(tmp_path / 'packet.onnx')
    _export('DeepVQE_S', model, checkpoint, packet, 2, verify=False)
    with pytest.raises(ValueError, match='frames per call 2'):
        check_export.compare(str(checkpoint), packet, mic, far, 30)
