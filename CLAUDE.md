# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Three independent product surfaces that share build conventions but must never share signal
grids or checkpoint contracts:

- **`pipelines/`** — the deployable conventional AEC + echo-aware NR/RES path (mono and
  4-channel), plus the DeepFilterNet2 (`pipelines/dfn/` hop glue, run by the `mono/aec_dfn_res` and `4ch/aec_bf_dfn_res` mains) and Align-ULCNet
  (`pipelines/{mono,4ch}/alignulcnet/`, on `stream/aiaec/ulcnet`) application examples that sit on top of it. This is the reference
  integration path; `AINR/` and `AIAEC/` models are not silently wired into it.
- **`AINR/`** — standalone AI speech-enhancement models (RNNoise-ERB, GTCRN, DeepFilterNet2,
  DeepFilterNet3): Python training/export side; the C runtime itself lives in `lib/ainr/<model>/`.
- **`AIAEC/`** — four neural AEC candidate architectures (Align_ULCNet, Align_CRUSE,
  DeepVQE_S, CAGCRN), every one a joint AEC+RES+NR route (no AEC-only candidate); Python
  training/export side, C runtime in `lib/aiaec/<model>/`.
- **`lib/ainr/`, `lib/aiaec/`** — the 6 models' C cores (single-model-release restructuring: each
  model builds and ships independently of the rest of its family); **`stream/`** — for DFN2,
  DeepVQE-S and Align-ULCNet the per-call lifecycle over the lib's per-frame functions (grid and graph
  selection, `StreamWork`, input range checks, STFT/ISTFT, N > 1 loops; see below).

## External dependencies: mid-transition, read this before touching build paths

AEC and NR used to be pure git submodules (`lib/aec`, `lib/nr`); audiolib (`common/` = shared
FFT/fast-math/SIMD) used to be resolved by a single hardcoded pin file. As of a recent
"dependency-path convergence" pass, the **default** build source for all three is sibling dev
checkouts next to this repo (`../AEC`, `../NR`, `../audiolib`), resolved by `lib/deps.mk` against
`lib/aec.pin` / `lib/nr.pin` / `lib/audiolib.pin`. The `lib/aec` and `lib/nr` git submodules still
exist, still carry a gitlink, and still build standalone — they are a second, not-yet-retired
record of the same two dependencies (`AEC_DIR=lib/aec/c_impl NR_DIR=lib/nr/c_impl` to force the
submodule checkout). Migrating the two gitlinks onto the `.pin` files and retiring the submodule
is a deliberately separate, not-yet-done step. Any Makefile or script that needs AEC/NR/audiolib
paths should `include`/call `lib/deps.mk` rather than hardcoding a relative path a second time —
that duplication is exactly what silently drifted out of sync before.

```bash
make -f lib/deps.mk bootstrap-deps   # clone whichever of ../AEC, ../NR, ../audiolib is missing, pinned
make -C pipelines check-pins         # verify AEC_DIR/NR_DIR/AUDIOLIB_DIR match their .pin (+ gitlink drift note)
```

## Common commands

```bash
# Build conventional mono examples + the DFN2 stage archive
make -C pipelines
# Build the 4-channel (AEC array instance) examples
make -C pipelines/4ch

# Tests (every C library/pipeline target takes SIMD=1 (default) / SIMD=0 (forced scalar, for
# NEON-vs-scalar A/B parity) and WERROR=1 (promote warnings to errors, the closest thing to lint)):
make -C pipelines test
make -C pipelines SIMD=0 test
make -C pipelines/4ch test
make -C AINR test               # also: test-simd (NEON+scalar in one run), test-pairs (all 15 DFN lookahead pairs)
make -C AINR/RNNoise-ERB test
make -C AIAEC test

# A single test binary, once built, runs standalone (binaries land in a config-keyed directory):
BIN="$(make -s -C pipelines print-bin-dir)"; ls "$BIN"

# Python side (training/export models, and the C<->Python parity suites) — run from repo root:
python3 -m pytest -q AINR/tests/test_dfn2_prepost_c.py           # a single file
python3 -m pytest -q AINR/tests/test_dfn2_prepost_c.py -k warmup # a single test by name
python3 -m pytest -q pipelines/tests/test_doc_layout_versions.py pipelines/tests/test_c_python_map.py
```

`make -C pipelines publish` re-checks pins before building any release artifact;
`check-pins` is the quick standalone preflight. `print-lib-path` (`AINR/`, `AIAEC/`, `pipelines/` and the `stream/` SDK Makefiles, `stream/common` for its debug archive `libstream_check.a`; not `AINR/RNNoise-ERB`) and, on
`pipelines/` and `pipelines/4ch`, `print-bin-dir` / `print-obj-dir` print the config-keyed build
output; `AINR/` and `AIAEC/` tests build into `build/simd<SIMD>-<hash>/`.

## Architecture that spans multiple files

**The model file pattern.** For DFN2, Align-ULCNet and DeepVQE-S there are two files per model.
`*_grid.{c,h}` is configuration and contract: grid math, the model I/O layout version, the tensor
descriptor, the state registration check (DeepVQE-S also the `DeepVqeStateId` enum and
`DEEPVQE_TIME_ORDER` / `DEEPVQE_FREQ_TAPS`). `*_process.{c,h}` is everything at run time: model
state, signal math, the model-I/O feature ring and state registration runtime, and the per-frame
pre/post functions. DFN3 keeps three files: `*_process.{c,h}` (feature normalization, mask/deep-filter
math and the per-stream model state), `*_model_io.{c,h}` (tensor windowing/batching and
recurrent-state registration) and `*_prepost.{c,h}` (the frequency-domain pre/post processing). For
DFN2, Align-ULCNet and DeepVQE-S the lib is per-frame functions plus the model state, and the per-call
lifecycle lives in the model's stream; DFN3, GTCRN and RNNoise-ERB have no stream layer and keep
their per-hop lifecycle classes (see the per-hop contract below). Each model has the files it needs:

| Model | Files under `lib/ainr/` / `lib/aiaec/` |
|---|---|
| DFN2 | `dfn2_grid`, `dfn2_process` |
| DFN3 | `dfn3_process`, `dfn3_model_io`, `dfn3_prepost` |
| Align-ULCNet | `ulcnet_grid`, `ulcnet_process` |
| DeepVQE-S | `deepvqe_grid`, `deepvqe_process` |
| GTCRN | `gtcrn_process` only |
| RNNoise-ERB | `rnnoise_erb/process` only |

GTCRN/RNNoise-ERB use their own `*_process_mask_validate`/`*_process_state_validate` /
`*_frame_finish` names instead of `frame_open`/`frame_finish`/`frame_bypass`, see below. Reading
just the model's `*_process.h` (and `*_grid.h` for the contract) is usually enough to
integrate DFN2, Align-ULCNet, DeepVQE-S, GTCRN and RNNoise-ERB, and `dfn3_prepost.h` for DFN3;
`*_process.c` is only needed to change the model's math itself. All 6 models' cores
now live under `lib/ainr/<model>/` / `lib/aiaec/<model>/` (the single-model-release restructuring);
`AINR/`/`AIAEC/` keep the Python training/export side only.

**Vocabulary.** The model I/O layer of a lib model is the CPU-side graph-boundary adapter (descriptor, feature windows, state registration; `<model>_grid` and `<model>_process` for DFN2, Align-ULCNet and DeepVQE-S, `dfn3_model_io` for DFN3); a stream `graph_io` is the library-internal per-(model, grid, N) graph port table of the exported graph (`stream/*/graph_io_*.h`: sample rate, fft, N, the input and output port lists), which `ainr_get_graph_info()` / `aiaec_get_graph_info()` report to the sample and which decides which N every entry accepts. `wiring` stays only for the `StreamWiring` struct of `stream_run.h`; `stage` only for units inside pipelines and AEC's `aec_stage_*`; `adapter` = callback adapter, `bridge` = sample-rate bridge, `front` = AEC front end.
`LAYOUT_VERSION` is a lib's tensor/carve contract (`DFN2_MODEL_IO_LAYOUT_VERSION_*`, `ULCNET_MODEL_IO_LAYOUT_VERSION`, `DEEPVQE_MODEL_IO_LAYOUT_VERSION`, `AEC_LAYOUT_VERSION`); a `graph_io` row carries none (the graph-io dumpers print the lib's and the Python pins compare it with the export metadata).

**PCM stream SDKs.** Each wraps a frequency-domain core with analysis STFT and synthesis ISTFT (a `freq_only` context, which only the `_freq` entries use, holds neither). The caller owns the accelerator. The run status of `stream/common/stream_run.h` goes back to postprocess: `STREAM_RUN_OK` (0) = every head written, `STREAM_RUN_NOT_STARTED` = the device state was not touched, any other value = it may be dirty. The library advances the state generation whenever the device state may no longer be the one to continue from; before a run the caller zeroes the accelerator's state (quantized zeros) when the generation differs from its value at the last zeroing.

| SDK | Integration contract |
|---|---|
| `stream/ainr/dfn2` | One int16 input, optional HPF, `AC_OLA_ACCUMULATE`, `frames_per_call` 1..64 (`DFN2HopIO.action`, a `StreamWorkAction`, says which hop runs the accelerator: `STREAM_WORK_SUBMIT` or `STREAM_WORK_BYPASS`). The full and the mask-only (lite) model are one build: `DFN2GridSpec.mask_only` picks the model at run time, one set of `dfn2_stream_*` entries (no variant symbol, no build switch). Post returns 1 and `dfn2_stream_valid_frames()` says how many of the call's frames carry a spectrum; the `_freq` entries take and give audio-scale spectra (the stream applies `dfn2_stft_scale()` / `dfn2_stft_unscale()`). At `frames_per_call` 1 the first `mask_lookahead` hops after init or reset carry no job (`STREAM_WORK_BYPASS`; the product returns an all-zero `StreamWork` with `STREAM_WORK_BYPASS`); at N > 1 every block is a job at any `mask_lookahead`. The customer entry is `stream/ainr/ainr.h` (`ainr_get_mem_size`, `ainr_get_graph_info` (ports, the filterbank table size `n_bins` / `n_bands`, `queue_frames`), `ainr_init(cfg, pool, bytes, &ctx)`, `StreamWork`; every entry refuses an N without a graph row with `AINR_ERR_NO_GRAPH`); `cfg.model_id` picks the model at run time (`AINR_MODEL_ID_FULL` 1, `AINR_MODEL_ID_LITE` 2 (the mask-only model), `AINR_MODEL_ID_FULL_L0` 3 (mask lookahead 0); 0 and an unknown value are `AINR_ERR_MODEL_ID`; one archive serves all three); `cfg` carries the grid's filterbank tables (`fb_fwd` / `fb_inv`, borrowed) and their band count `n_bands` (init refuses one other than the grid's, so a config without it fails), which the sample loads from `fb_<cfg.sr>_<gi.n_bands>.bin` under its table directory (sizes `gi.n_bins` / `gi.n_bands`) with `ainr_fb_file_load()` of `stream/ainr/ainr.h` before `ainr_init`: no library reads a file. The grids of every model are `stream/ainr/dfn2_grids.h` (keyed by model id), the one table of `ainr.c` and the pipeline examples. |
| `stream/aiaec/deepvqe_s` | Mic and far int16 inputs, `AC_OLA_ACCUMULATE`, `frames_per_call` N 1..64, used by every registered grid alike (the 512 grid's first-hop PCM differs from its pre-batching history as a result). One call carries N frames through `deepvqe_stream_{pre,post}_process` (and `_freq`), the same entries at every N. The PCM delay is one hop at every N, with no pre-roll. A job that did not succeed contributes a zero spectrum (fail-closed); every state-generation advance also empties the CCM ring. The library (`lib/aiaec/deepvqe_s/deepvqe_process.{c,h}`) has per-frame functions only (`pre_frame`, `views`, `validate_run`, `post_frame`, `zero_state`) and no per-call latch; `deepvqe_stream.{c,h}` owns the sequence (guards, the raw mic spectra kept from pre to post, the all-N-frames-then-synthesis order, `zero_state` on a dirty run) and refuses a non-finite `_freq` bin with `STREAM_ERR_RANGE` (-2) before it moves. |
| `stream/aiaec` (`aiaec.h`) | The customer-facing entry over DeepVQE-S and Align-ULCNet (PCM and `_freq` families; spectrum-domain callers use `AcStft` + `_freq`; grids for both models: 16kHz/256, 16kHz/512, 48kHz/1024). `cfg.model_id` picks the model at run time: `AIAEC_MODEL_ID_E2E` (1, DeepVQE-S, takes mic and far) or `AIAEC_MODEL_ID_HYBRID` (10, Align-ULCNet, takes a linear AEC's residual and far); 0 and any other value are refused with `AIAEC_ERR_MODEL_ID` before the grid is read, there is no default. One `libaiaec.a` serves both models; the customer headers name the models by these neutral ids only. `aiaec_get_graph_info(cfg, &gi)` reports the graph of a configuration and `aiaec_init(cfg, pool, bytes, &ctx)` returns 0 or a negative `AIAEC_ERR_*` (N is `cfg.hop_in / (cfg.fft / 2)`, computed by the caller; only an N with a graph — 16kHz/256 N = 1, 16kHz/512 N = 1 and 4, 48kHz/1024 N = 1 and 2, the library's graph table — is accepted: `aiaec_get_mem_size`, `aiaec_get_graph_info` and `aiaec_init` refuse any other N in the model stream's range with `AIAEC_ERR_NO_GRAPH`). `AiaecInput.kind` is `AIAEC_INPUT_MIC_FAR` (`u.mic_far`) or `AIAEC_INPUT_RESIDUAL_FAR` (`u.residual_far`); `gi.input_kind` names the configured model's. `aiaec_front_*` (declared in `aiaec.h`) serves the hybrid model only (the end-to-end model is `AIAEC_ERR_INPUT_KIND`; 0 or an unknown id `AIAEC_ERR_MODEL_ID`). For both models at every N the output trails the input by one model hop (`fft / 2` samples); the library trims and flushes nothing. Preprocess fills a `StreamWork`, postprocess takes the run status. NaN/Inf input (and, on the Align-ULCNet float PCM entry, a sample beyond 2^112) is refused before any state change: the model stream returns `STREAM_ERR_RANGE` (-2) and the product maps it to `AIAEC_ERR_NONFINITE_INPUT`; the product keeps no scan of its own. |
| `stream/aiaec/ulcnet` | Feed the linear AEC's float residual, raw far and one alignment event per hop (`UlcnetStreamEvent`) to `ulcnet_stream_pre_process()`. The stream owns the call lifecycle and the input range check: a NaN/Inf spectrum bin (PCM entries: a NaN/Inf sample or one beyond 2^112) returns `STREAM_ERR_RANGE` (-2) before any state moves. Reprime after an alignment change (at N = 1 that hop is a `STREAM_WORK_BYPASS` call: `io` all zero), and pass the error spectrum through on bypass. An alignment event restarts only the model (in a packet stream, `frames_per_call` N >= 2, the graph does it before the event hop); no entry restarts the stream's own analysis or synthesis, so the PCM entries give the samples of the `_freq` entries around an `AcStft` / `AcIstft`, event hops included, and N = 8 PCM equals the N = 1 stream. |

**Customer headers.** A board sample includes `stream/ainr/ainr.h` (AINR; it carries the header-only `ainr_fb_file_load()` for the filterbank table file), `stream/aiaec/aiaec.h` (AIAEC; it declares the hybrid model's front end `aiaec_front_*`, implemented in `libaiaec_front.a`, which links the AEC library; an end-to-end caller links neither) and, for an 8 / 16 kHz host only, `stream/ainr/bridge/ainr_bridge.h` (`docs/maintenance/models.md` §13). `ainr.h` and `aiaec.h` are self-contained: each carries the run-contract block of `stream/common/stream_run.h` verbatim under its guard `STREAM_COMMON_RUN_H` (so both compile in one unit), and a customer release ships no `stream_run.h`. `stream_run.h` is library-internal (the model streams, `stream_mem.h`, `graph_io.h` and `stream_check.h` include it): edit it, then paste the block into both product headers; `make -C stream/common check-public-headers` fails when a copy differs. `graph_io.h`, `graph_io_*.h` and `stream_mem.h` are library-internal, not customer headers. Include roots: a product's header directory alone (`stream/ainr` or `stream/aiaec`, no `stream/aiaec/front` root); `stream/ainr/bridge` plus the audiolib roots (`common/` and `common/include`) only for `ainr_bridge.h`. `check-public-headers` compiles each product's set as C99 `-Wpedantic` and C++11 with that root alone and the whole set with `stream_check.h` as one unit, and checks C linkage.

**One archive for every model.** `make -C stream` merges the five stream archives (aiaec, deepvqe_s, ulcnet, ainr, dfn2; every member name distinct) into `libai_audio.a` (`print-lib-path`; `print-sources` lists the sources an SDK makefile compiles for the same archive), and `make -C stream test` force-loads the whole archive with audiolib into one program and a shared object (a duplicate symbol fails the link), walks every model id of both headers (`stream/tests/test_ai_audio.c`) and audits members and exports. `ainr_bridge`, `aiaec_front` and audiolib stay separate archives. The model is never a build-time binding any more: there is no product header, no `AIAEC_MODEL` knob; the per-model tests are built once per model with `-DAIAEC_TEST_MODEL_ID` / `-DAINR_TEST_MODEL_ID` (a test fixture: the id their configs carry).

`ainr.h` / `aiaec.h` report the graph a configuration runs, before init and from the same config: `ainr_get_graph_info(&cfg, &gi)` / `aiaec_get_graph_info(&cfg, &gi)` give the numeric model ID (`cfg.model_id` echoed), N, the ports as a `StreamWiring` (each state port names its `peer`), for AIAEC the `input_kind`, and for AINR the filterbank table size (`n_bins`, `n_bands`) and `queue_frames` (the output trails the input by `queue_frames + 1` model hops); no file name. A configuration whose N has no graph row is refused by every entry (`get_mem_size`, `get_graph_info`, `init`, both families) with `AINR_ERR_NO_GRAPH` / `AIAEC_ERR_NO_GRAPH` (-11), after the N range check (`*_ERR_FRAMES_PER_CALL`). `ainr_init` / `ainr_init_freq` take no info argument. `StreamMemReq`, `StreamPortShape` and `StreamWiring` live in `stream/common/stream_run.h` together with `StreamWork`, which holds the block's signal and head tensors (the block is carried verbatim by `ainr.h` and `aiaec.h`). The per-graph tables (`stream/ainr/graph_io_dfn2.h` with `GRAPH_IO_DFN2_ROWS` for both full models and `GRAPH_IO_DFN2_LITE_ROWS`, `stream/aiaec/graph_io_{deepvqe,ulcnet}.h`; one `GraphIoRow` = sample rate, fft, N, input and output counts, state count and every port shape, the last `state_count` ports of each list the states, equal at both ends; the helper `stream/common/graph_io.h` with `graph_io_find` / `graph_io_expand`, tested by `make -C stream/common test-graph-io`) are compiled into the libraries; their state shapes are the only record of the exported recurrent state. The library reports no file: every sample opens one `SAMPLE_MODEL_DIR/nvt_model.bin`, whose release control is outside this repo (the 48 kHz graphs of the two full models have identical ports, so no port comparison tells them apart). The optional SDK-free debug checker `stream/common/stream_check.{h,c}` (`StreamDeviceDesc`, `stream_check_ports(&gi.ports, ...)` for the opened wiring, `stream_check_work(&gi.ports, &work)` per block, error `STREAM_PORT_ERR_WORK` -111) is its own archive `libstream_check.a` (`make -C stream/common`); no product library carries it and the release board samples do not link it. A board sample binds by index, never by name: inputs = signal inputs, then state inputs; outputs = head outputs, then state outputs; state k is input `signal_in_count + k` and output `head_out_count + k`. Align-ULCNet at N > 1 has `frame_reset` as the last signal input; the stream fills it as the last input of the `StreamWork` and the sample moves it like any other signal. The release board samples carry no pre-check: they size every input buffer (states included) and describe it to the accelerator from `gi.ports`, and leave a shape mismatch with the opened graph to the accelerator SDK at `net_set` / `net_proc` (whether it compares the full shape or only the size is unverified). Their always-compiled safety guards stay: the opened graph's port counts equal `gi.ports`' and fit the arrays, every state pair has `zero_point` 0 at both ends and a shared host buffer holding both ends (`state_ports_guard`), and the element counts are checked when features are copied in, outputs are bound and heads are read. The board samples are model-neutral (no model name in code or output): each sets `cfg.model_id = SAMPLE_MODEL_ID` (a number, `#define` per sample, overridable with `-D`), and `SAMPLE_PROFILE` (default 1) switches timing output. Float I/O is a compile-time choice of the AI3 samples (`FLOAT_IN` / `FLOAT_OUT`, default 0; the model stays fixed point and the hardware converts at the boundary). These models inherit the state port types, so set both alike (a mixed setting is a compile-time warning; see `docs/maintenance/float-io-board-ab.md` for the board A/B). `docs/maintenance/graph-wiring.md` has the details and the pins.

DFN3, GTCRN and RNNoise-ERB expose frequency-domain cores. CAGCRN and Align-CRUSE have no C code (Python model and ONNX export only; the application does the mask multiply). At the spectrum level, desktop pipelines use `stream/ainr/dfn2/dfn2_stream.h` (`_freq`) and `stream/aiaec/ulcnet/ulcnet_stream.h` (`_freq`); board samples use `stream/ainr/ainr.h` (`ainr_*_freq`), with `stream/ainr/bridge/ainr_bridge.h` for an 8/16 kHz host. `pipelines/dfn/dfn_hop.h` is the hop glue over `stream/ainr/dfn2` and `stream/ainr/bridge` (example code, no ABI). The [model manual](docs/html/models/index.html) contains the per-hop examples.

**Layering and per-hop contract.** DFN2, Align-ULCNet and DeepVQE-S: the lib holds per-frame functions and the
model state (features and their normalisation, the model I/O window, lookahead rings, per-frame
post-processing, output and state validation, zero state with the generation, reset); it has no
per-call latch and includes no stream header. The stream holds the per-call lifecycle (submit or
bypass, the tensor views handed out, finish / fail / bypass sequencing), the STFT / ISTFT, N > 1 as N
per-frame lib calls around one accelerator call, and the input range checks (`STREAM_ERR_RANGE`,
-2, through `stream_plane_within()` of `stream/common/stream_mem.h`; the product maps it to `*_ERR_NONFINITE_INPUT`). The lib
verbs are the same in all three: `pre_frame` (N calls, one per frame), `views` (once per accelerator
run, after the last `pre_frame`: NaN-fills the lib-owned heads and publishes the tensor views),
`validate_run` (`<M>_PREPOST_OK` accepted; `<M>_PREPOST_ERR_NONFINITE` (-2) refused: the registered state is zeroed and the generation advances once,
inside the lib), `post_frame` per frame (DFN2 also `post_frame_identity`), `zero_state`. The stream
calls `zero_state` once for a run status other than `STREAM_RUN_OK` and `STREAM_RUN_NOT_STARTED` (and
for `ERR_NONFINITE` from `post_frame`), never after a refused `validate_run`. A failed or refused call gives the
identity frames (DFN2: `post_frame_identity` per frame; DeepVQE-S: zero spectra; Align-ULCNet: the
error spectrum), N of them. Missing a stream post before the next pre is a caller bug: the next call returns -1.
DFN2: with `frames_per_call` 1 the first `mask_lookahead` hops after init/reset have no job
(`DFN2HopIO.action` = `STREAM_WORK_BYPASS`, the generation does not move, the output is zero spectrum with
`dfn2_stream_valid_frames()` 0); with N > 1 every block is a job at any `mask_lookahead` (the heads are frames
T - N + 1 - M .. T - M, the first block's first M heads belong to frames before the start and are
discarded, silence), latency L + D, the same entries at every N. Align-ULCNet and DeepVQE-S
have no such hops (DeepVQE-S no pre-roll at any N); Align-ULCNet has identity hops after an alignment
boundary at N = 1 (`ulcnet_stream.h`: `STREAM_WORK_BYPASS`, no `pre_frame`, no `views`, the hop is the error spectrum and `ai_rc` is not read; a reprime hop is a BYPASS call whose `pre_process` still returns 1).

DFN3, GTCRN and RNNoise-ERB have no stream layer and keep the earlier class (the documented exception, unchanged):
DFN3 `pre_process_freq()` → `frame_open()` → accelerator fills the tensors → `frame_finish()` (`frame_bypass()`
after a commit `frame_finish()` refused or on any failure) → `post_process_freq()` → push to `AcIstft`;
missing a `frame_finish`/`frame_bypass` before the next `pre_process`/`post_process` call is a caller bug, the
next call returns -1. DFN3's first `mask_lookahead` hops after init/reset have no complete graph window, so
`pre_process_freq` returns 0, no frame is opened, no accelerator job runs and the registered state and the
generation do not move; the post-processed spectrum is zero with valid 0. GTCRN/RNNoise-ERB have no
`mask_lookahead`/warm-up concept at all: a callback failure is instead caught by their
`*_mask_validate`/`*_frame_finish` finite-check, which (if the NaN-filled output sentinel the
caller's own code must set before the call stays NaN) zeroes the registered state and advances the
generation on that same hop, regardless of the callback's own return code.

**State ownership and the generation counter.** Recurrent state is either registered by the host
(pointer+count pairs, all-or-none) and owned in caller memory, or left to a hardware accelerator
that tracks its own quantized copy. A `*_state_generation()` counter advances on every reset, every refused `validate_run` (or DFN3 / GTCRN / RNNoise-ERB commit) and every `zero_state` after a dirty run (the stream does this for a run
status other than `STREAM_RUN_OK` and `STREAM_RUN_NOT_STARTED`); an Align-ULCNet alignment restart
(`frames_per_call` N = 1) advances it too; at N > 1 the graph restarts the model before the event
hop and the generation stays, unless the run was `STREAM_RUN_NOT_STARTED`, which advances it once. Any accelerator-side state must be reloaded with quantized zero whenever the generation
differs from its value at the last zeroing (not just at init/reset) or it will carry stale state
into the next real frame; a board sample keeps no failure flag of its own. An accelerator call that fails is a `zero_state` by the stream (state zeroed, generation advances once); one that returns `STREAM_RUN_NOT_STARTED` leaves state and generation alone (the Align-ULCNet N > 1 event call above excepted).

**Caller-owned memory.** `*_grid_make(spec, grid)` → `*_get_mem_size(cfg, ...)` → caller allocates one block
→ `*_init(cfg, pool, bytes, ...)`. The model streams (`StreamPoolDesc`) and the rate bridge (`AinrBridgeMemReq`) fill a descriptor at sizing that `init` requires back and compares whole; `ainr_init`, `aiaec_init` and `aiaec_front_init` take the `StreamMemReq` byte count only (a larger pool is fine, a smaller or misaligned one is `*_ERR_POOL`); the DFN2, DeepVQE-S and Align-ULCNet prepost classes return a `size_t` count (0 = refused) and have no descriptor. DFN3, GTCRN and RNNoise-ERB keep `*_init_ex` with their own descriptor. No internal `malloc`, except the optional `aec_create` / `dfn3_prepost_create` helpers (with their `*_destroy`) documented in each header, which allocate the pool with `aligned_alloc` or `posix_memalign` and free only what they allocated. A `CARVE_VERSION`/layout-version constant and a
descriptor hash must bump together whenever a struct's carved layout changes size — both are
checked by `pipelines/tests/test_doc_layout_versions.py` and guard against a stale caller pool
being handed to a newer library build.

**Frequency domain only inside models.** Framing, windowing, FFT/IFFT belong to the application
via audiolib's `AcStft`/`AcIstft`; model libraries only ever see/produce spectra. The model streams'
PCM entries run that STFT/ISTFT for the caller, and `ainr_bridge` (an 8/16 kHz host) resamples; a
caller that owns its analysis uses the `_freq` entries. The `_freq` entries (`dfn2_stream`, `ulcnet_stream`, `deepvqe_stream`, `ainr_*_freq`,
`aiaec_*_freq`) take and return spectra.

**The 4-channel flow is an `Aec` array instance (`AecConfig.n_mics == AEC_ARRAY_MICS`).** One
`aec_init` builds the four lanes, the shared delay estimator, the aligned far ring and the fusion /
gain stage (`src/aec_array.c` in the AEC repo). The per-hop
shape is `aec_process_linear` → `aec_get_array` (lane error spectra for the caller's SRP/BF) →
`aec_process_residual(&AecBeam)` → `aec_get_residual` → `aec_apply_gain` / `aec_apply_cng`. The
instance exposes no beamformer: the caller supplies the BF weights and spectrum. The `array_sample_*`
files under `pipelines/4ch/` are sample-side helpers (init in one place, SRP/BF), not a library.

**Python <-> C parity is enforced, not aspirational.** Changes to model math are expected
Python-first; the C mirror is then checked bit-exact (or against a frozen, previously-measured
tolerance) by dedicated parity suites (`pipelines/tests/pyc_parity/`,
`AINR/tests/test_python_c_prepost_parity.py`, and friends) that hash the sources they judged into
their result JSON. `docs/c_python_function_map.md` plus
`pipelines/tests/test_c_python_map.py` keep the C/Python symbol mapping and function counts in
sync — update the map in the same change as adding/removing a C function with a Python twin.

**Documentation.** The public entry point is `docs/html/index.html`. Group integration procedures under the corresponding model or pipeline, with detailed contracts in its reference directory. `docs/README.md` links the Markdown integration references. `docs/maintenance/README.md` covers the
submodule/dependency workflow in more depth than the section above.

## Working across this repo's tree

Because AEC/NR/audiolib are developed in sibling directories (`../AEC`, `../NR`, `../audiolib`)
rather than inside this repo, a change that spans a model library and its conventional-algorithm
counterpart touches two separate git repositories. Commit and push inside the dependency's own
repo first, then bump its pin (`lib/aec.pin`'s `AEC_COMMIT`, etc.) in the same Audio_ALG commit —
never land a pin bump without the commit it points to already existing upstream.
