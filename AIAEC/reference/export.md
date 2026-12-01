# AIAEC ONNX export and calibration

The accelerator graphs are stateless: convolution windows, attention rings
and recurrent state are explicit rank-4 graph inputs and outputs. Each output
has exactly the shape of the input it continues: a window input is cut by a
Slice on the input side and the new frame is concatenated, so a runtime can
bind every `*_out` to the address of its input (`state_binding =
in_place_same_address`). `export_graph` checks that structure on every file it
writes (`validate_inplace_state_contract` in `_onnx_contract.py`, a wrapper over
`validate_inplace_state_graph` in `AINR/onnx_streaming_contract.py`). Each
window declares the end it drops in the graph metadata (`state_window_drop`:
`first` for a time-ordered window, `last` for a newest-first ring) and the
validator accepts exactly that Slice range. Complex values use real/imaginary
pairs.

One calibration run produces both deployment artifacts: it exports and
parity-checks the ONNX graph the tensors bind to (default `<output>.onnx`,
override with `--onnx`) from the same wrapper in the same process, then
records the calibration frames against it. Run it from the model directory:

    python3 inference.py calib \
      --checkpoint checkpoint.pth \
      --primary-dir /path/to/primary_wavs \
      --far-dir /path/to/far_wavs \
      --frames 8192 --format bin \
      --output calib/model

--frames-per-call N (DeepVQE-S and Align-ULCNet, default 1) records a graph
that runs N STFT frames per call. The graph and every recorded tensor carry N
frames and --frames counts calls, so `--frames 2048 --frames-per-call 4`
records 8192 frames. The board graph rows register N = 1 at 16 kHz / FFT 256,
N = 1 and 4 at 16 kHz / FFT 512 and N = 1 and 2 at 48 kHz / FFT 1024
(`stream/aiaec/graph_io_*.h`); another N exports but no board sample binds it.
A file's short last block is dropped, except for Align-ULCNet with --events,
which keeps it zero-completed.

`--select COUNT` makes the capture scan every recording and write only the
COUNT invocations a selection keeps (each tensor's extreme frames, inside the
graph too, then k-means picks), with an analysis page beside the output
(`--report`). Whole frames are held only for the frames a selection can
pick; every other frame leaves a few numbers per tensor. `--frames` is
refused with it. `--jobs N` deals the recordings to N
processes and gives the same frames as one:

    python3 inference.py calib \
      --checkpoint checkpoint.pth \
      --primary-dir /path/to/primary_wavs \
      --far-dir /path/to/far_wavs \
      --select 1000 --jobs 8 --format bin \
      --output calib/model

`--skip-edges SEC` leaves out the frames within SEC seconds of each
recording's start and end (at `--frames-per-call N`, every packet holding
one). The stream still runs through the first ones, so the state of the first
frame kept is the one the board would have there, but none of them is
captured: a recording's first and last frames can set ranges no steady frame
reaches. With or without `--select`; the report then records where each
recording's frames start (`source_starts`), which `PTQ/calib_analyze.py` and
`PTQ/quant_sim.py` read instead of looking for zero states (every capture
records its state inputs, `state_inputs`). A selection, from `--select` or
`calib_analyze.py analyze --output`, records where each recording's kept
frames start in it, so it reads back with its recordings either way. Align-CRUSE, which needs one
stream from a fresh state, refuses it, and so does Align-ULCNet with
`--events` at N = 1, whose event hops restart the state inside a recording.

An artifact captured without it is analysed and reduced with
`PTQ/calib_analyze.py analyze ARTIFACT --output SELECTED`. The capture frames
each recording as the deployed stream does (audiolib `AcStft` at center 0: the
first frame's left half is zeros, the last partial hop is completed with
zeros), not with the training's centred `torch.stft`.

`PTQ/quant_sim.py` estimates what the converter's min/max ranges lose. The
ranges come from the calibration artifact given to the converter, and it
compares the float graph with a copy that quantises every tensor, on the
calibration frames or on another capture (`--against`):

    python3 PTQ/quant_sim.py calib/model --against calib/bad.npz --trim 0.5

It lists the tensors and frames that lose the most and where on a frame the
loss starts. For each one it says whether the tensor's own grid is too coarse
for that frame (a range stretched by values elsewhere) or the frame goes past
the range, and gives the frame's float RMS and the error's RMS in the tensor's
units: on a frame whose values are near zero the cosine drops while the error
stays small. A second list gives the frames of the output with the largest
error. `--sensitivity` quantises each group of tensors that share one range
alone and lists the groups by the output error each causes and its share of
the error with all of them quantised: where the output's loss comes from,
frame by frame on the recorded state (the stream run's circulating error is
not attributed). The groups' errors add, grow or cancel downstream, so a
share is not what leaving that group in float would save. Weights stay
float: `--bits` sets the activations' width only. `--fuse` models a converter that runs a Conv,
ConvTranspose or Gemm and the activation reading it as one operator: an
output that only one activation of `--fuse-ops` (default Relu, PRelu,
LeakyRelu, Clip) reads, and that is no graph output, is not quantised. The
report lists those pairs to hold against the converter's layer list; an
ELU model needs `--fuse-ops Elu`. `--channels NAMES` lists each channel's
largest value and typical size for the named tensors: whether a few
channels set a wide range, which a per-channel rescaling folded into the
weights around the tensor would narrow, or every channel reaches it on a
few frames. `--spikes FRAMES` lists, for each of those frames, the tensors
whose largest |value| on it is far above their usual one (`--spike-ratio`,
default 10 times), in graph order, and marks `start` where an event that
sets a range may start (none of the tensors it reads is listed).
A state input holds what the frame before wrote, so trace on a capture of
whole recordings (`--against`), whose frames are consecutive, rather than
on a `--select` artifact.
Capture the recordings to check without `--select` (`--frames`
large enough for all of them); then the quantised copy also runs as a stream
on its own state.

`export_onnx.py` remains available for a graph-only export:

    python3 export_onnx.py \
      --checkpoint checkpoint.pth \
      --output output/model.onnx --verify

The DeepVQE-S graph ends at the input of the model's last conv (`ccm_up`), ONNX
`/Add_5_output_0`, shaped `[1, 32, N, (bins + 1) / 2]`, and carries 15 state
tensors (no ccm_up history state); the host runs the conv. Every export
(`export_onnx.py`, and `inference.py calib`, which exports the graph too) writes
the conv's weights beside the graph as `<graph stem>.ccm_up.bin`: int32 36,
32, 4, 3, then 13824 float32 in `[output][head channel][time oldest first][frequency]`
order with the three-vector map folded in, and nothing after. The graph's
metadata JSON records it as `host_weights.ccm_up` (file, shape, sha256). On
the board it goes next to the graph as `deepvqes/ccm_up.bin`
(`stream/aiaec/deepvqe_ccm_up_file.h` loads it for `AiaecConfig.ccm_up_weights`).
It must come from the same export as the graph: nothing on the board checks the
pairing, the JSON hash does. An equalized checkpoint (`equalize.py`) exports
both from the new checkpoint.

DeepVQE-S has `check_export.py`, which runs one recording through the
trained model and through the exported graph in FP32, followed by the host
conv built from the weights file exported beside the graph (its sha256 is
checked against the JSON), and prints how far apart they are (see
`DeepVQE_S/README.md`). With `--calib ARTIFACT [--bits 16]` it also rounds the
graph's head to an asymmetric min/max grid over its range on that calibration
artifact's frames (the artifact must be the graph's own capture: another
checkpoint, layout or a missing hash is refused) and reports the taps and enhanced error in dB and the per-frame taps
cosine (median and the five lowest frames, with the taps RMS and the error
RMS): what the head's own rounding costs after the host conv. It is a
measurement and does not affect the exit status. The board's per-layer tool
ends at `Add_5`; the taps exist only on the host, and this option estimates
them.

DeepVQE-S also has `equalize.py`, an optional cross-layer equalization of
the checkpoint for 8-bit weights. Export and calibrate from the checkpoint it
writes, since its state inputs carry the rescaled channels. See
`DeepVQE_S/README.md`. Another model takes part by adding its channel table
to `AIAEC/_equalize.py`.

For Align-ULCNet, --primary-dir contains materialized linear-error WAVs (see
"Align-ULCNet linear-error provenance" below), or, with --primary-is-mic, RAW
microphone WAVs. For the end-to-end models it contains microphone WAVs.
Relative WAV paths in the
primary and far trees must match; differently-tokened names
(mic_001.wav vs lpb_001.wav) pair via an explicit --pair-replace mic:lpb
rule.

Calibration formats:

- --format bin: tensor/tensor_0000.bin, tensor/tensor_0001.bin, and so on, plus
  manifest.json. Each file is one complete ONNX input tensor, including batch
  dimension. This is the board-facing format.
- --format npz: one NumPy archive plus `<name>.calib.json` beside it. The graph exported by the same run is
  `<name>.onnx` with its own `<name>.json`; the report has a different name so the two never share a file.

If --format is omitted, a .npz suffix selects NPZ; otherwise BIN is used.
Generated calib/ directories are ignored by Git.

Align-ULCNet supports --max-delay-frames D in both export and calibration.
The same D must be used for the ONNX graph, calibration artifact and CPU state
allocation. D changes state shapes, not learned weight shapes.

Align-ULCNet calibration uses the available training-domain
linear_error + raw_far WAV pair. Board deployment supplies the same raw_far;
the report records both fields so a mismatch is detectable.

Align-ULCNet linear-error provenance. The calibration frames describe the
error signal of one specific front end, the unified AEC's analysis seam
(`aiaec-linear-error-v4`, `error_input_seam = analysis_formed`). A pre-made
--primary-dir therefore has to come from that front end and carry a stamp:

- a `linear_error.contract.json` inside the directory (written by a
  --primary-is-mic run), or
- a `linear_error.done.json` corpus ledger next to it (the dataset
  generator's ledger) that records the contract it was written under; a
  fingerprint-only ledger does not count, and a ledger that does
  not claim every chunk sequence under the directory (a half re-rendered
  corpus) is refused.

The stamp must equal the checkpoint's own `linear_aec` contract. A retired
contract version or behaviour hash, a different contract, an internally
inconsistent stamp or a stamp taken from another seam is refused before the
ONNX graph or the artifact is written. A directory with no stamp is refused too,
unless --allow-unstamped-linear-error is passed (Align-ULCNet, without
--primary-is-mic only); the override emits a warning and the report records
`linear_error_stamp.origin = unstamped_override`.

--primary-is-mic is the self-stamping route: the checkpoint-matched frozen
PBFDKF derives the stems from RAW microphone WAVs in-process, writes them to
`<output>_linear_error/` with a `linear_error.contract.json` made from the
checkpoint's contract, and records `primary_source = raw_mic_via_frozen_pbfdkf`.
The sidecar is written last, so an interrupted run leaves stems without a
stamp.

The calibration report (`<name>.calib.json`, or `manifest.json` for BIN) is
stamped as well: `linear_aec_contract_version`, `aec_behavior_hash`,
`linear_aec_contract_hash`, `error_input_seam` and `linear_error_stamp`
(origin `sidecar`, `corpus_ledger`, `derived_in_process` or
`unstamped_override`). `PTQ/calib_analyze.py` refuses an Align-ULCNet artifact
with no stamp, a contract version other than the current one, or a retired
behaviour hash, both when loading it and when writing a selection (`calib
--select` checks the same on its own report); regenerate such an artifact with
`inference.py calib`. A BIN directory without its `manifest.json` names no
model family, so this check cannot run there and the analysis page says so. Export
(`export_onnx.py`) and `inference.py` refuse a checkpoint whose recorded
behaviour hash is retired; `--input-is-linear-error` is an evaluation-only
bypass that does not look at the supplied WAV's origin. None of this is
enforced in C: the C libraries and pipelines never refuse a model by front-end
version, the contract travels as metadata (ONNX props, JSON sidecar, the
`ULCNET_MODEL_IO_FRONTEND_CONTRACT` identifier) and is checked on the Python
side and by committed tests.

[返回本主題](../README.md)
