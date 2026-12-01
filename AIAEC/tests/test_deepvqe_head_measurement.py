"""``check_export.py --calib``: what rounding the DeepVQE-S head to its
calibration range costs after the host's conv, measured on a recording."""

import os

import pytest

pytest.importorskip('onnxruntime')

from AIAEC.DeepVQE_S import check_export  # noqa: E402

from test_calibration_select import COUNT, _calib, work  # noqa: E402,F401


@pytest.mark.parametrize('name, extra', [
    ('measure.npz', ['--frames', '100000']),
    ('measure_bin', ['--select', str(COUNT), '--format', 'bin'])])
def test_the_heads_rounding_is_measured_after_the_host_conv(
        work, name, extra):  # noqa: F811
    _calib(work, extra, name)
    stem = os.path.splitext(name)[0]
    graph = str(work / (stem + '.onnx'))
    # The capture exports the graph and, beside it, the host conv's weights.
    assert os.path.isfile(str(work / (stem + '.ccm_up.bin')))
    mic, far = (str(work / side / 'w0.wav') for side in ('primary', 'far'))
    results = {
        bits: check_export.compare(
            str(work / 'dv.pth'), graph, mic, far, 40,
            calib=str(work / name), bits=bits)
        for bits in (16, 6)}
    fine, coarse = (results[bits]['quantised_head'] for bits in (16, 6))
    # The FP32 rows are unaffected: the rounded head is a measurement.
    assert check_export.within_rounding(results[16])
    lo, hi = fine['range']
    assert lo <= 0.0 <= hi and hi > lo
    assert fine['step'] == pytest.approx((hi - lo) / 65535)
    assert len(fine['worst']) == check_export.WORST
    assert all(0.0 <= k < 40 for k, *_ in fine['worst'])
    assert fine['cosine_median'] > 0.999
    # A coarser grid costs more, in cosine and in dB.
    assert coarse['cosine_median'] < fine['cosine_median']
    assert coarse['taps']['whole_db'] > fine['taps']['whole_db'] + 20
    assert coarse['enhanced']['whole_db'] > fine['enhanced']['whole_db']


def test_a_weights_file_from_another_export_is_refused(work, tmp_path):  # noqa: F811
    _calib(work, ['--frames', '64'], 'pair.npz')
    weights = work / 'pair.ccm_up.bin'
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(bytes(data))
    mic, far = (str(work / name / 'w0.wav') for name in ('primary', 'far'))
    with pytest.raises(ValueError, match='not the ccm_up file'):
        check_export.compare(str(work / 'dv.pth'), str(work / 'pair.onnx'),
                             mic, far, 8)
