# Align-ULCNet

Hybrid `linear AEC -> joint RES + NR` reference candidate. Inputs are the
**frozen production linear-AEC error** and far-end reference. That frontend
runs on the context-only seam (Python: `enable_res=False`, `return_res_context=True`; C lane:
`AecConfig.residual = AEC_RESIDUAL_STATE`) and the
error is its analysis seam (`get_formed_output()`, the C `AecResidualView.formed_hop`): the real
selected linear residual of every hop, which can exceed the capture on a hop
where the rendering guard of `lib/aec` would publish the capture. The guard
selects the rendering base only and never alters this input; see
`dataset_gen/README.md`, "The `linear_error` front-end contract". The target is
the common denoised, echo-free, early/dereverberated near-end speech. It is
not a direct neural AEC. This target is the project's comparison contract and
should not be reported as an upstream checkpoint-equivalent setting.

## Grid and training

The historical 16 kHz dataset default uses FFT/window/hop 512/512/256; materialization, packing, training and Python inference also accept 256/256/128. Keep the two corpora/checkpoints separate and match the model grid to its materialized frontend. The streaming ONNX exporter accepts three deployed profiles: 16 kHz/256, 16 kHz/512 and 48 kHz/1024; any other grid is refused. The 48 kHz grid uses 1024/1024/512 and needs a checkpoint trained for its frequency dimensions. The checkpoint, ONNX and runtime must agree on attention history `max_delay_frames` (D). The matched-filter count in the upstream AEC is independent of D. [Delay profiles and memory](reference/delay.md)

The supplied config uses Adam, peak LR `2e-3` at 16 kHz / FFT 256 and the paper's `4e-3` at 16 kHz / FFT 512 and 48 kHz, and STFT-consistent PLCPA with power `0.3` and complex weight `0.7`. It selects the best checkpoint by validation. [Training and dataset](../reference/training.md)

The model ships one self-contained config per board grid: `config_16k_256.ini`, `config_16k_512.ini` (`max_delay_frames = 32`) and `config_48k.ini`. `--config` is required, so a grid is always chosen; each file carries its own `[signal]`, `packed_dir` and `output_dir` ([per-grid configs and grid options](../reference/training.md)):

```bash
python3 train.py --config config_16k_512.ini --packed-dir /path/to/packed/all --gpu 0 --mmap
```

The logit window of the graph is the score kernel's time size and is fixed per grid by the library's graph rows (`stream/aiaec/graph_io_ulcnet.h`, reported by `aiaec_get_graph_info()`, mirrored by `SCORE_WINDOW_BY_GRID` in `export_onnx.py`): 9 at 16 kHz / FFT 256 (`config_16k_256.ini`), 5 at 16 kHz / FFT 512 and 48 kHz (the constructor default). The exporter refuses any other, so a FFT 256 checkpoint trained with the constructor's score kernel does not export.

## Release data kept out of the customer manual

The customer manual lists only `{sr, fft, hop_in, model_id}` (`AIAEC_MODEL_ID_HYBRID`, 10, is this model's id; the customer header carries no model name). The rest is resolved by `stream/aiaec/aiaec.c`, which serves both AEC models from one archive: the delay depth. The library's table (`stream/aiaec/graph_io_ulcnet.h`, reported by `aiaec_get_graph_info()`) names no graph file: the sample opens `SAMPLE_MODEL_DIR "/nvt_model.bin"` for every row, and which `model.bin` is delivered is controlled by the release. The delay depth is `D = ceil(0.5 s * sr / model_hop)`: 63 at 16 kHz / FFT 256 (hop 128) and 32 at 16 kHz / FFT 512 (hop 256). The exported alignment depth must equal it; when the checkpoint's depth differs, pass `--max-delay-frames D` to export and calibration (for example `--max-delay-frames 32` for a 16 kHz / FFT 512 export). Quantization choices (the sample's model directory) and the physical graph files are release data, not manual content.

## Graph port order

Inputs are the signal inputs followed by the four state inputs; outputs are the head (`output`, the planar complex mask) followed by
the four state outputs named `<input>_out`; state `k` is input `signal_in + k` and output `1 + k` with equal shapes. The signal
inputs are `error_mag`, `far_mag`, `error_cos`, `error_sin` (layout 18, `--frames-per-call 1`: 8 inputs, 5 outputs); at
`--frames-per-call N > 1` (layout 19) `frame_reset` `[1, N]` is appended as the last signal input (9 inputs, 5 outputs). One
description generator produces both. `StreamWork` carries the block's signals and the head, and `aiaec_get_graph_info()` reports the
graph's wiring (`AiaecGraphInfo.ports`, including the four state shapes, `logit_history` `[1, 32, W, D]` with the row's window W, and a `peer` per state port) from the library's table (`stream/aiaec/graph_io_ulcnet.h`); the sample binds by
position, never by name. The stream computes `frame_reset` from the per-hop events (hop 3 of a packet alone: `0 0 1 0 0 0 0 0`) and the
sample moves it like any other signal input. `AIAEC/tests/test_aiaec_bind_info_pin.py` compares the `StreamWork` views of real pre calls
with a fresh export for N = 1 and N = 4 (16 kHz / FFT 512) and asserts this name order. Fixed-point state ports need `zero_point` 0 at both ends
(the sample's `state_ports_guard` refuses a graph that does not). The sample sizes every input buffer from `gi.ports` and hands that shape to the accelerator, so a graph exported for another grid, N or D is left to the accelerator SDK at `net_set` / `net_proc`; whether the SDK compares the full shape or only the size is unverified.

## Alignment events in Python (`--events`)

The C stream restarts the model on an alignment event: the linear AEC reports `(changed, solid)` per model hop, and a hop is an event when `changed`, or when `solid` turns 0 -> 1 after an earlier hop (`prev_solid` is carried across packets). An event hop resets the model state at that hop and is a residual bypass (enhanced frame = error spectrum); at `--frames-per-call N > 1` it is the packet graph's `frame_reset[1, N]` control (1.0 on the event hop). The Python PBFDKF has no delay-state accessor, so Python cannot derive the pairs from the mic/far WAVs; it replays them from a record file. The whole rule lives once, in `alignment_events.py` (`EdgeTracker`); inference and calib both use it, so N = 1 and N > 1 see the same events.

```
python3 AIAEC/Align_ULCNet/inference.py checkpoint.pth mic.wav far.wav out.wav --frames-per-call 4 --events mic.events.json
python3 AIAEC/Align_ULCNet/inference.py calib ... --frames-per-call 4 --events RECORD_OR_DIR
```

Record file: one record per real model hop, in order (record k = STFT frame k = the k-th model hop; "hop 3" is index 2). The count must equal `ceil(samples / hop_len)` at the model rate; a padding hop never belongs in the record, and frames after the last record (the analyser's tail frame, packet padding) are never events.

| format | content |
|---|---|
| `.json` | `{"schema": "aiaec-align-events-v1", "events": [[changed, solid], ...]}`, a bare list, or items `{"changed": 0, "solid": 1}` |
| `.csv` | header `changed,solid` (an optional `hop` column must count 0, 1, 2, ...) |
| `.npz` | 1-D integer arrays `changed` and `solid` |

Values are 0/1. No file carries a precomputed restart flag. Behaviour:

- Inference prints `alignment events: ...` and, at N > 1, `packet K frame_reset 0010` (N = 4, an event on hop 3) for the first packet and every packet holding an event. The streaming STFT/ISTFT keep running through an event, as in every C entry. Not valid with `--mic-dir`.
- Calib takes a file (one pair) or a directory with `<relative wav name without .wav>.events.json|csv|npz` per pair; a missing or wrong-length record is an error. N > 1 captures `frame_reset` as exact 0.0/1.0 (policy `binary_control_no_ptq`, no range, no quantization). N = 1 has no control input: an event hop restarts the state and is not captured (it is a bypass the accelerator never runs) and does not count in `--frames`. The report gains `alignment_events` with the number of replayed event frames. With `--events` the last real hops are kept: a short final packet is zero-completed to N and its padding slots carry `frame_reset` 0, so an event on the last real hop is captured.
- Without `--events` nothing changes: no event ever occurs, only whole packets are captured (a short tail is dropped, as before) and the outputs are bit-identical to before.
- Verified with random weights against the C `_freq` stream and ONNX Runtime (`tests/test_aiaec_packet_ort_events.py`); there is no formal quantized graph or board run yet.

## Deployment reference

Connect the linear AEC’s float residual and the raw far-end hop with `ulcnet_stream_pre_process()` (the `_freq` form takes spectra). Each call carries `io.action`: a real inference job (SUBMIT) or an alignment reprime (BYPASS). Follow the PCM SDK’s run-status and state-generation contract (`aiaec.h`); a NaN, an Inf or a PCM sample beyond 2^112 is refused with `AIAEC_ERR_NONFINITE_INPUT`. [PCM stream and frequency-domain APIs](../../docs/html/models/align-ulcnet/index.html)

- [Inference parity and alignment events](reference/alignment.md)
- [Choosing a delay profile](reference/delay.md)
- [Stateless graph, state tensors and calibration](reference/deployment.md)
