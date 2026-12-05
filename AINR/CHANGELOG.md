# Changelog

## Unreleased

### 2026-12-05: `ainr.h` names no longer say ERB (rename only; ABI unchanged)

- **Renamed.** The customer-visible names of `stream/ainr/ainr.h` that said ERB now say filterbank:

  | Old | New |
  |---|---|
  | `AinrConfig.erb_fwd` / `erb_inv` / `n_erb` | `fb_fwd` / `fb_inv` / `n_bands` |
  | `AinrGraphInfo.n_erb` (`gi.n_erb`) | `n_bands` (`gi.n_bands`) |
  | `AINR_ERR_ERB_TABLES` | `AINR_ERR_FB_TABLES` (value still -12) |
  | `ainr_erb_file_load()` | `ainr_fb_file_load()` (same arguments: path, `n_bins`, `n_bands`, `fb_fwd`, `fb_inv`) |

  The `ainr_status_text()` text for -12 is now "filterbank tables missing, of another size or invalid".
- **ABI.** Struct sizes, field order and offsets, and the value -12 are unchanged; only names changed. The table file name is unchanged: `fb_<sr>_<bands>.bin` (for example `fb_16000_24.bin`; a sample builds it as `fb_<cfg.sr>_<gi.n_bands>.bin`).
- **Header guard.** `make -C stream/common check-public-headers` now also refuses the whole word `erb` (case-insensitive, between non-letters) in `ainr.h`, `aiaec.h`, `ainr_bridge.h`, `stream_run.h` and `stream_check.h`.
- **Who must change.** SDK and sample code that sets `AinrConfig`, reads `gi.n_erb`, compares with `AINR_ERR_ERB_TABLES` or calls the loader uses the new names; a sample's loader call becomes `ainr_fb_file_load(path, gi.n_bins, gi.n_bands, fb_fwd, fb_inv)`. Everything inside `lib/` and `DFN2StreamConfig.erb_fwd` / `erb_inv` keep their names.

### 2026-12-05: DFN2 is two files, `dfn2_grid` and `dfn2_process`; SDK sources change

- **`lib/ainr/dfn2`.** `dfn2_grid.{c,h}` hold configuration and contract: the grid, `DFN2ModelIoDescriptor` with `dfn2_model_io_descriptor_default()` / `_validate()`, `dfn2_model_io_layout_version()` with `DFN2_MODEL_IO_LAYOUT_VERSION_FULL` / `_MASK_ONLY`, and `dfn2_registration_check()`. `dfn2_process.{c,h}` hold everything at run time: the model state, the signal math, the model-I/O feature ring and state registration runtime (`dfn2_model_io_mem_size()`, `_init()`, `_push_features()`, `_validate_state()`, `_reset()`, `_state_generation()` and the rest) and the `dfn2_prepost_*` per-frame functions with `DFN2Model`. `dfn2_model_io.{c,h}` and `dfn2_prepost.{c,h}` no longer exist; an include of `dfn2_prepost.h` or `dfn2_model_io.h` becomes `dfn2_process.h` (which includes `dfn2_grid.h`). No function, type or macro is renamed, `DFN2_PREPOST_CARVE_VERSION` (15) and the layout versions (8, 9) are unchanged, and the audio output is bit-exact.
- **Archives and SDK sources.** `libainr_prepost.a` keeps its name and now holds `dfn2_grid.o`, `dfn2_process.o`, the `dfn3_*` objects, `gtcrn_process.o` and `rnnoise_process.o` (the two `dfn2_model_io.o` / `dfn2_prepost.o` members are gone). `make -C stream print-sources` lists `dfn2_grid.c` and `dfn2_process.c` instead of the model_io and prepost sources (11 sources in all); an SDK makefile that compiles that list replaces those sources.
- **Export metadata.** The `c_model_io` string of a fresh DFN2 export is `dfn2_process.c/dfn2_grid.h`. Graphs exported earlier keep the old string; nothing reads it at run time.

### 2026-12-05: `ainr.h` status values and `AinrConfig` order, the bridge construction API, the DFN2 stream entries (ABI change: rebuild every caller)

- **`ainr.h`.** Status values: `AINR_ERR_FRAMES_PER_CALL` -6 -> -5, `AINR_ERR_POOL` -7 -> -6, `AINR_ERR_SEQUENCE` -9 -> -7, `AINR_ERR_ERB_TABLES` -8 -> -12 (-1..-4, -10 and -11 are unchanged), so the codes both products share (`NULL`, `MODEL_ID`, `GRID`, `IN_HOP`, `FRAMES_PER_CALL`, `POOL`, `SEQUENCE`, `NONFINITE_INPUT`, `NO_GRAPH`) have one value and one text in `ainr_status_text()` and `aiaec_status_text()`. `AinrConfig` is `{sr, fft, hop_in, model_id, erb_fwd, erb_inv, n_erb}` (`model_id` moves from after `n_erb` to fourth; a positional initializer of more than three fields changes meaning). `AINR_ALIGNMENT` and `AINR_MODEL_ID_NONE` leave the header: the pool alignment is `StreamMemReq.alignment`, and 0 is still refused with `AINR_ERR_MODEL_ID` (status text `model id is 0 or not a model of this library`, the same in `aiaec_status_text()`). The `_freq` family holds no conversion scratch any more (its pool is smaller); the spectra it takes and gives stay audio scale.
- **`ainr_erb_file.h` is folded into `ainr.h`.** `ainr_erb_file_load()` (static inline, body unchanged) and its file-layout comment are in `stream/ainr/ainr.h`, which includes `<stdio.h>`; `stream/ainr/ainr_erb_file.h` is deleted. The library still reads no file: the loader is header-only and unused in library translation units. No symbol or behaviour changes; only includes change, an AINR caller at 48 kHz includes `ainr.h` alone.
- **`ainr_bridge.h`.** `ainr_bridge_get_mem_requirements()`, `ainr_bridge_init_ex()`, `ainr_bridge_create()` and `ainr_bridge_destroy()` are replaced by `ainr_bridge_get_mem_size(cfg, AinrBridgeMemReq *req)` (0, or -1 with `req` untouched) and `ainr_bridge_init(cfg, pool, pool_bytes, req, &bridge)` (0, or -1 with `bridge` NULL and the pool unwritten). `req` is required and compared whole with what `get_mem_size` gave for `cfg` (before, a descriptor with `bytes` at or above the required count was accepted). `AinrBridgeMemReq` has the 32-byte `StreamPoolDesc` layout: `backend_id` becomes `reserved0`. `AINR_BRIDGE_DESCRIPTOR_VERSION`, `AINR_BRIDGE_BACKEND_NE10`, `AINR_BRIDGE_MODEL_HOP` and `AINR_BRIDGE_BIN_LIMIT_BITS` leave the header (a bin beyond 2^68 in magnitude, audio scale, is refused as before). `AINR_BRIDGE_LAYOUT_VERSION` (1 -> 2: the descriptor content changed), `AINR_BRIDGE_DELAY_DENOMINATOR`, `ainr_bridge_added_delay_exact()`, `ainr_bridge_get_counters()` and `ainr_bridge_get_host_hops()` move to the new `stream/ainr/bridge/ainr_bridge_internal.h`, which is not a customer header (tests and the pipeline examples include it). Pool at 16 kHz / fft 256: 117,856 -> 117,840 B (the heap-ownership field is gone).
- **`dfn2_stream.h`.** One entry set at every N: `dfn2_stream_pre_process` / `post_process` and the spectrum entries `_pre_process_freq` / `_post_process_freq`; the `_packet*` entries, `_freq_dual`, `dfn2_stream_hop_size` and the `valid` out-parameters are removed and `dfn2_stream_valid_frames()` reports how many frames of the last post carry a spectrum. `DFN2StreamMemReq` is `StreamPoolDesc` and `dfn2_stream_init_ex()` is `dfn2_stream_init(cfg, pool, bytes, desc)` with `desc` required and compared whole; `DFN2_STREAM_DESCRIPTOR_VERSION`, `DFN2_STREAM_ERR_RANGE` and `DFN2_STREAM_BIN_LIMIT_BITS` are removed, a refusal is `STREAM_ERR_CONTRACT` (-1) or `STREAM_ERR_RANGE` (-2) of `stream_mem.h`. `DFN2HopIO` is `{action, inputs, outputs, state_generation}`; a BYPASS call returns all of it zero (generation 0) and still returns 1, as does every post. The `_freq` entries take and give audio-scale spectra: the stream multiplies by `dfn2_stft_scale()` and `dfn2_stft_unscale()` once, and `pipelines/dfn/dfn_hop.h` scales nothing. Every context carries the `[N][n_bins]` work planes (the enhanced frames of a PCM call, the model-scale estimate of a `_freq` call). `DFN2_STREAM_LAYOUT_VERSION` 8 -> 9; `build_flags_hash` folds the grid fields in struct order, the stream layout and prepost carve versions, the high-pass setting and `freq_only`. Pools (64-bit host, 48 kHz / 1024, N = 1, full model): PCM 151,792 -> 151,808 B, `freq_only` 84,272 -> 88,400 B.
- **`lib/ainr/dfn2`.** `dfn2_grid.{h,c}` hold the grid functions (moved out of `dfn2_process.c`), `dfn2_grid_make(spec, grid)` takes its input first, `dfn2_model_io_priv.h` is folded into `dfn2_model_io.h` and `DFN2ModelIOState` is `DFN2ModelIoState`. `DFN2ModelIoDescriptor` has 12 fields (48 bytes; the six model-interior fields are gone). `dfn2_prepost_get_mem_size(cfg)` returns the byte count (0 = refused) and `dfn2_prepost_init(cfg, pool, bytes)` replaces `init_ex`, `create` and `destroy`; `DFN2PrepostMemReq`, its build hash, `dfn2_enhance_spectrum()` (the aligned reference), `dfn2_model_io_frame_slot()` and `dfn2_model_io_validate_arrays()` are removed, and the output pointers `*_next` are `*_out`. The per-frame functions return the `DFN2_PREPOST_*` enum: `validate_run` refuses with `DFN2_PREPOST_ERR_NONFINITE` (-2, was -1); `pre_frame` and `post_frame` return `READY` / `NOT_READY`. `dfn2_model_io_validate_state()` only reads; the caller zeroes with `dfn2_model_io_zero_recurrent()`. `DFN2_PREPOST_CARVE_VERSION` 14 -> 15; `DFN2Prepost` pool 79,984 -> 79,968 B (48 kHz, 1/1).
- **Tests and targets.** `make -C stream/ainr test-ainr-<job>` is `test-<job>` (`test-model-id`, `test-graph-io`, `test-block`, `test-batching`, `test-freq`, `test-nonfinite`, `test-pool-gates`, `test-state-generation`, `test-latency`, `test-atten-lim`); `verify-vs-sample` is `verify-vs-oracle`; the dfn2 suites are `lifecycle`, `freq_entries`, `freq_only`, `pool_size`, `packet_equiv`, `lookahead_blocks`, `erb_partition`, `check_erb_file`. `test-link-only-ainr` is removed: `make -C stream test` (`stream/tests/test_ai_audio.c`) runs every model id through both families and checks the shared status codes and texts, and `audit-symbols` requires every function `ainr.h` and `aiaec.h` declare to be exported. `stream_fnv1a_u32` and `stream_saturate_s16` are removed from `stream/common` (`ac_fnv1a_u32` and `sk_clip_scale_to_s16_arr` are called directly); the `print-cflags` target and `RANLIB` leave `stream.mk`.

### 2026-12-04: no file name in `AinrGraphInfo`, one rule for an N without a graph, compact graph table

- `AinrGraphInfo` is now `{model_id, frames, ports, n_bins, n_erb, queue_frames}`: `file` and `erb_file` are removed, the library reports no file name. Every board sample opens one flat `SAMPLE_MODEL_DIR "/nvt_model.bin"` for every model, grid and N (the release controls which graph is delivered, outside this repo); the sample builds the ERB table name `SAMPLE_TABLE_DIR "/fb_<cfg.sr>_<gi.n_erb>.bin"` (`cfg.sr` is the model grid's rate; a bridge sample on a 16 kHz host uses 48000) and loads it with `ainr_erb_file_load()`, which checks the header `n_bins` / `n_erb`. The per-model and per-grid names (`dfn2/nvt_model_16k_n1.bin`, `dfn2_l0/...`, `dfn2_lite/...`) are gone.
- `AINR_ERR_NO_GRAPH` (-11) is returned by every entry (`ainr_get_mem_size`, `ainr_get_graph_info`, `ainr_init`; PCM and `_freq` families) for an N in 1..64 that has no graph row; N > 64 stays `AINR_ERR_FRAMES_PER_CALL`, checked first. `ainr_get_mem_size` and `ainr_init` used to accept such an N. Graph rows: full model 16 kHz / 256 N 1, 8 and 48 kHz / 1024 N 1, 2; mask lookahead 0 model 16 kHz / 256 N 1, 8, 32 kHz / 512 N 1, 4 and 48 kHz / 1024 N 1, 2; mask-only model 48 kHz / 1024 N 1.
- Graph table: `GRAPH_IO_DFN2_ROWS` (shared by both full models: the shapes do not depend on the lookahead pair) and `GRAPH_IO_DFN2_LITE_ROWS`, rows of `GraphIoRow` (sample rate, fft, N, input / output / state counts, every port shape, the last `state_count` ports of each list the states). The model key, the layout version, the file name, `mask_lookahead` and the ERB file name are no longer part of a row; `GraphIoDfn2Row` and the `graph_io_dfn2_*` finders are replaced by `graph_io_find()` / `graph_io_expand()`.
- `make -C stream/ainr graph-io-dumper` prints the library's layout version per row (no `file` line; row ids `dfn2_<full|lite>_<sr>_<fft>_n<N>`), and `tests/test_dfn2_port_order.py` compares the export metadata with that value; each 48 kHz full row is compared with both the mask lookahead 1 and the mask lookahead 0 export. `make -C stream/ainr work-dumper` no longer prints a `graph` line (a configuration it accepts always has a graph; a refused one prints `rc -11`).
- The board samples carry no pre-check any more (`SAMPLE_CHECK`, the per-block `stream_check_work()` and the start-up port-type print are removed; `FLOAT_IN != FLOAT_OUT` is a compile-time `#warning`). They keep the port-count, state-port (`zero_point` 0, shared host buffer) and element-count guards; input buffers are sized from `gi.ports`, so a graph with other shapes is left to the accelerator SDK at `net_set` / `net_proc` (whether it compares the full shape or only the size is not verified). `stream_check.{h,c}` and `libstream_check.a` stay as an optional debug aid the release samples do not link.

### 2026-12-03: one archive runs every model (`DFN2GridSpec.mask_only`)

- The mask-only (lite) model is a run-time grid field: `DFN2GridSpec.mask_only` (new last field; `DFN2Grid.mask_only`), read by `dfn2_grid_make()` (0 or 1, else `DFN2_GRID_ERR_MASK_ONLY`, -14; with 1 `df_order` is range-checked and stored 0, `df_lookahead` must be 0 and `df_bins` may reach `n_bins`). `-DDFN2_MASK_ONLY` is refused by `dfn2_grid.h` (`#error`); the variant link symbol `dfn2_variant_*` and `DFN2_REQUIRE_VARIANT_LINK()` are gone, so one set of objects serves both models and units mix freely. The layout version is `dfn2_model_io_layout_version(grid)` (8 full, 9 mask-only; the bare `DFN2_MODEL_IO_LAYOUT_VERSION` macro is gone). ABI: `DFN2_PREPOST_CARVE_VERSION` 13 -> 14, `DFN2_STREAM_LAYOUT_VERSION` 7 -> 8; rebuild every caller. Both models' output is bit-identical to the previous builds (stream, prepost and direct-call goldens at N 1 and 4, PCM and spectrum, poison and reset cases).
- `stream/ainr`: the `MASK_ONLY` make knob is gone (passing it is an error); one `libainr.a` / `libdfn2_stream.a` serve `AINR_MODEL_ID_FULL`, `AINR_MODEL_ID_LITE` and `AINR_MODEL_ID_FULL_L0` (`dfn2_grids.h` carries the lite row with `mask_only` 1), and `AINR_ERR_MODEL_ID` is only for NONE and an unknown id. The lite board sample is the same archive with `-DSAMPLE_MODEL_ID=2`. Pools (64-bit host): lite 48 kHz / 1024 N=1 PCM 91,504 -> 91,616, `_freq` 32,192 -> 32,304 (`dfn2_stream`: 91,408 -> 91,520, `freq_only` 23,888 -> 24,000); the full models' pools are unchanged.
- Tests: the dfn2 stream suites run once per model (`-DDFN2_TEST_MASK_ONLY=0` / `1`); `test-both-models` (`tests/models_consumer.c`: both models from the one prebuilt archive, no variant symbol) replaces `test-variant-guard`. The ainr per-model suites run for the full and the lite model (`-DAINR_TEST_MODEL_ID`), `test-ainr-graph-io` for all three, `test-link-only-ainr` runs full and lite from the one archive, `work-dumper` is built per model (`EXTRA_CFLAGS=-DAINR_TEST_MODEL_ID=...`); `make -C stream test` runs the lite model too; `check-public-headers` has one pass. The host suites of `stream/ainr` and `stream/ainr/dfn2` link the built archives (`libainr.a`, `libdfn2_stream.a`, audiolib) instead of recompiling the library into every test binary. Python: `test_dfn2_mask_only_c.py` builds its driver with `-DDFN2_TEST_MASK_ONLY=1` and checks that the mask-only views carry no deep-filter head or pathway window (NULL, 0 elements); `test_dfn_lookahead_link.py` proves one build links and runs both models; `test_dfn2_runtime_grid.py` pins both models' pool identity against its Python mirror of the unified structs; `test_dfn2_port_order.py` builds the three dumpers from the one source tree.
- `StreamWork`: the entries past `input_count` / `output_count` are zero (stated in `ainr.h`, `aiaec.h` and `stream_run.h`; `ainr.c` zeroes the block before filling it, as `aiaec.c` already did), so a reused block of the lite model holds no stale head entry.

### 2026-12-03: the model is chosen at run time (`AinrConfig.model_id`)

- `AinrConfig` gains `model_id` (after `n_erb`): `AINR_MODEL_ID_FULL` (1), `AINR_MODEL_ID_LITE` (2), `AINR_MODEL_ID_FULL_L0` (3), macros of `ainr.h`. `AINR_MODEL_ID_NONE` (0) and any other value are refused with `AINR_ERR_MODEL_ID` by every entry before the grid is read; there is no default. ABI change: rebuild every caller.
- `ainr_product.h` and the build-time binding `AINR_PRODUCT_MODEL_ID` are gone; `dfn2_grids.h` takes the ids from `ainr.h`. One archive serves all three ids (the entry above).
- `AinrGraphInfo.model_id` echoes `cfg->model_id`. The customer header names the models by these ids only (no model name).
- Tests: `test-ainr-product` is `test-ainr-model-id` (one binary: NONE and an unknown id refused first; every model resolves its grids); the per-model suites and `work-dumper` take the configs' id from `-DAINR_TEST_MODEL_ID` (default: the full model). The board samples set `cfg.model_id = SAMPLE_MODEL_ID`.

### 2026-12-03: `ainr.h` is self-contained

- `ainr.h` carries the run-contract block of `stream/common/stream_run.h` verbatim (guard `STREAM_COMMON_RUN_H`), so a release ships no `stream_run.h` and needs only the `stream/ainr` root (audiolib roots for `ainr_bridge.h`; `stream/common` only for the debug `stream_check.h`).
- The board sample reads its input from `/mnt/sd/audio/input/AINR/`.

### 2026-12-02: `ainr_get_graph_info()`, no `AinrInfo`

- `ainr_get_graph_info(const AinrConfig *, AinrGraphInfo *)` reports, before init and from the same configuration, the graph the product runs: `file` (relative to the sample's model directory), `model_id`, `frames` (N), `ports` (`StreamWiring`, a `peer` per state port), `erb_file`, `n_bins`, `n_erb` and `queue_frames`. A valid configuration without a graph returns `AINR_ERR_NO_GRAPH` (-11); other refusals are those of `ainr_get_mem_size()`, in its order, and `info` is zeroed.
- `AinrInfo` is removed: `ainr_init(cfg, pool, bytes, &ctx)` and `ainr_init_freq(...)` have no info argument, and the output delay (`queue_frames + 1` model hops) is `AinrGraphInfo.queue_frames`.
- The ERB loader is `stream/ainr/ainr_erb_file.h` with `ainr_erb_file_load()` (was `dfn2_erb_file.h` / `dfn2_erb_file_load()`); load `gi.erb_file` with `gi.n_bins` / `gi.n_erb` before `ainr_init()`.
- `StreamMemReq` and `StreamWiring` (with `peer` per port) are in `stream/common/stream_run.h`; `stream_check_ports()` and the new `stream_check_work()` (`STREAM_PORT_ERR_WORK`, -111) in the optional debug checker `stream/common/stream_check.h` (renamed from `stream_bind.h`; its own archive `libstream_check.a`) replace the sample-side graph tables and `GRAPH_IO_CHECK_WORK`, which are library-internal. Rebuild the samples.

### 2026-11-28: calibration outputs are checked before the run

- A BIN `--output` written with a trailing separator (`calib/x/`) put the graph at `calib/x/.onnx`, which created the directory the final write then refused as existing, after the whole scan. Every calibration writer (`inference.py calib` of DeepVQE-S, Align-ULCNet, DeepFilterNet2/3 and GTCRN, `inference_batch.py calib`, RNNoise-ERB `--dump-calib`, `PTQ/calib_analyze.py analyze --output`) now drops trailing separators and, before any work, refuses a BIN output that exists (a dangling link included) and a file the run also writes (`--onnx`, `--report`; `analyze --out`, `--json`) at the output path or inside a BIN output (`calibration_io.calibration_output`). An NPZ output is still overwritten.

### 2026-11-27: calibration captures frame audio as the deployed streams do

- The DeepVQE-S, Align-ULCNet and DeepFilterNet2/3 captures (`inference.py calib`, `inference_batch.py calib`) analysed each recording with `torch.stft(center=True)`: the first frame's left half was the start reflected, and a recording of a whole number of hops got one frame more at its end. The deployed streams use audiolib's `AcStft` at its default (center 0): the first frame's left half is zeros. The captures now frame as the streams do (`calibration_io.stream_stft`: zeros in front, then `center=False`; `center=False` alone would start a hop late), and push a recording's last partial hop completed with zeros, so a recording of S samples gives ceil(S / hop) frames, the hops the Align-ULCNet event records count. Training keeps its framing.
- Only each recording's first frame changes, and the last one (completed with zeros, not reflected); for a recording of a whole number of hops the extra last frame is gone. Artifacts captured before differ there, and the states recorded after those frames differ with them; recapture before converting. A C test runs `AcStft` at the streams' configuration on the same audio and compares every frame, the first and last included.

### 2026-11-27: calibration captures choose their own frames (`--select`, `--jobs`)

- `inference.py calib` of DeepVQE-S, Align-ULCNet, DeepFilterNet2 and DeepFilterNet3, and `inference_batch.py calib` of both DeepFilterNets, take `--select COUNT`: the capture scans every recording, keeps only the frames a selection can pick (each tensor's extreme frames, inside the graph too, and a fixed set of fill candidates), and writes the COUNT chosen frames with an analysis page (`--report`, default `<output>.report.html`). Whole frames are held only for the frames a selection can pick; every other frame leaves a few numbers per tensor. The frames written are the ones `PTQ/calib_analyze.py analyze` chooses from a capture of every frame.
- `--jobs N` (not the batch captures, whose invocations mix adjacent recordings) deals the recordings to N processes running the same command on their share; the scans merge in recording order, so the frames written do not depend on N.
- Without `--select` a capture writes the same bytes as before. `--frames` (`--batches`) still defaults to 256 there and is refused with `--select`; `--jobs` and `--report` need `--select`; Align-CRUSE, which needs one uninterrupted stream, refuses `--select`; Align-ULCNet refuses `--events` with `--jobs`. With `--primary-is-mic` and `--jobs`, the parent derives the linear-error stems once and the processes read them.
- The shared code is `CalibrationFrames` in `AINR/calibration_io.py`; GTCRN and RNNoise-ERB keep their captures as they were.

### 2026-11-27: `PTQ/calib_analyze.py`: `analyze` writes the selection, every tensor inside the graph counts by default

- `analyze` chooses the frames and, with `--output`, writes them; `select`, `apply` and `layers` are gone (their output is in `analyze`'s printout, page and `--json`), and so is `--max-clip-pct` with everything it priced (the drop budget, the "drop the extremes" comparison, the SQNR-versus-frames-dropped curve, the value share clipped). The page is a report now: the frame dropping, the drop slider and the `keep.json` download are gone, and its per-frame charts hold at most 2000 bars, so a large pool no longer makes a huge page. `coverage` scores the artifact it is given (the selection that is converted) and lost `--keep`.
- The graph beside the artifact is replayed by default (`--onnx PATH` names another, `--inputs-only` skips it; an `.npz` with no graph beside it is analysed from its inputs). `--jobs N` reads BIN files and replays the graph on N threads; the result does not depend on N.
- A BIN directory needs no `manifest.json`: its frames are read against the graph's input shapes and types (files sorted by their number, every file's size checked). With a manifest, its shapes must agree with the graph; without the graph, the manifest's shapes are used. Without one, the model family, the Align-ULCNet front-end stamp, the source files and the unquantised inputs cannot be checked, and the page says so. A written selection records its state inputs (`state_inputs`), since it need not start on a fresh state.
- Every analysis runs on one scan of the frames, the same one a `--select` capture runs: on a pool of up to 2000 frames the choice and every statistic are as before; a larger pool keeps the extremes and ranges exactly and draws the k-means fill (and, for a tensor too large for 2 million values, the SQNR sample) from the 2000 frames of smallest key. Every value still enters the SQNR estimate when a tensor's values fit.
- New: the sources are split into groups, each left out in turn, and the page lists how far each tensor's values on the group left out go past the grid the others set, the source going furthest and the share of frames past (no validated threshold). Tensors that reach a Softmax through no activation are marked (the walk back stops at an activation's output): a clipped attention score flattens what the Softmax picks.
- Ranges are judged on the grid that is quantised: leaving a source out reports how much its input's grid (not its min-max span) narrows, which is how much the step shrinks, with the 16-bit step before and after and the frames of that source holding the ends that move; on a symmetric grid a minimum that moves while the bound does not buys nothing. The tensors inside the graph are judged on an asymmetric grid holding 0, so an all-positive tensor whose minimum narrows is no longer reported as clipped.
- One channel (or position) far above the median is told three ways: fixed (on a typical frame, and the same one on at least half the frames), taking turns among a few (the page names up to three with their shares), or set by a few loud frames. Before, a few channels taking turns were reported as fixed on one of them. Each concentration entry gains `top_shares` and loses the per-index `profile`, which nothing read.

### 2026-11-25: `PTQ/calib_analyze.py --onnx` follows the tensors inside the graph

- The converter takes a minimum and maximum for every tensor, and a frame whose inputs look ordinary can hold the extreme of a tensor inside the graph. `--onnx [PATH]` (default: the graph the calibration run wrote beside the artifact) replays every frame through the float graph with onnxruntime, one frame per invocation with its own recorded state, and records each internal tensor's minimum and maximum per frame. Without the option nothing changes, and neither `onnx` nor `onnxruntime` is imported.
- `select --onnx` also keeps the frames holding those extremes: chosen greedily (a rectifier's 0 or a saturated gate is reached on most frames, so one frame per end would waste the count), after the input ones, and most important first when `--count` cannot take them all. With `--max-clip-pct` above 0 they are taken from the frames the budget leaves; the budget still ranks frames by the inputs, so the selection is then also compared against every frame. The keep file records the graph, and `select --onnx` prints what a choice from the inputs alone would have lost.
- New `layers` subcommand: compares a selection (`--keep keep.json`) with the pool, tensor by tensor: the share of each range kept and the percent of frames holding a value outside it. `analyze --onnx` adds the same comparison to the HTML report and its conclusions.
- The graph is refused when its input names, shapes or element types are not the artifact's, or when both it and the report record a `checkpoint_sha256` or a `state_layout_version` and they differ; a non-finite internal value is refused. `analyze --onnx` skips the replay for a model that needs one contiguous stream (no selection is made for it). Write `--onnx` after the artifact, or as `--onnx=PATH`. The ranges are those of the float ONNX tensors: a converter's later range passes and the gates inside a recurrent operator are not modelled.
- About 2 ms per frame for DeepVQE-S at 16 kHz / 256 on a desktop core. A DeepVQE-S frame is about 0.3 MB (the alignment rings), and an artifact is loaded whole, so size the pool to the machine's memory.

### 2026-11-24: `PTQ/calib_analyze.py` scores min/max grids only

- The converter takes each tensor's range from the minimum and maximum of one calibration set shared by the 8x8, 16x8 and 16x16 formats, so the KL, MSE, percentile and EMA estimates are gone. `--bits` (default `8,16`) scores every width side by side.
- `--count` defaults to 1000 and is an upper bound: a smaller pool is kept whole. `--max-clip-pct` defaults to 0 (was 0.1) and drops nothing at that value; the budget counts every recorded value exactly. The kept frames hold each input tensor's minimum and maximum, and k-means thins the rest; a `--count` equal to the number of those frames keeps exactly them.
- `--scheme asym|sym|pow2`. Under `asym`, the recurrent-state inputs (first frame all zero) are scored on the symmetric grid. `pow2` rounds the symmetric bound up to a power of two, the scale of a fixed-point input; frames the budget drops that lie inside the final grid come back.
- `select` prints the selection next to random subsets of the same size and the frames kept per source. `analyze` adds, at budget 0, a 0.1 % budget for comparison, the range lost without each source and how the range grows as sources are added; its HTML report is in Chinese with generated conclusions.
- New `coverage` subcommand: scores the ranges of an artifact (or of a `--keep` selection) on a held-out artifact of the same graph, refuses one from another checkpoint, grid, N or lookahead, and warns when the two share source file names.
- A `drop_frames` entry outside the artifact is refused (it used to be ignored), and `select --output` checks the name against the format before it writes the keep file.
- `inference.py calib` is unchanged: it captures from the start of each file in seeded file order until `--frames`, so capture a large pool (`--frames` well above 1000) and let `select` keep the count.

### 2026-11-22: DFN2 libraries read no file; the sample passes the ERB tables and opens the graph file

- `AinrConfig` is `{ sr, fft, hop_in, erb_fwd, erb_inv, n_erb }`: the grid's ERB tables (`erb_fwd` bin-major `[n_bins][n_erb]`, `erb_inv` band-major `[n_erb][n_bins]`), borrowed for the context's life, with their band count `n_erb` (the `n_erb` out-parameter of `graph_io_dfn2_erb_file()`; `ainr_init[_freq]` returns `AINR_ERR_ERB_TABLES` before the pool is written when it is not the grid's, so a zero-initialised config that sets only the two pointers is refused). The sample loads `fb_<sr>_<n_erb>.bin` (format unchanged, still produced by `DeepFilterNet2/export_erb_matrix.py --format bin`) with the header-only `stream/ainr/dfn2_erb_file.h` (`dfn2_erb_file_load()`, default directory `SAMPLE_ERB_DIR` = `/mnt/sd/dfn2_blobs`).
- `AinrInfo { queue_frames; mask_lookahead; }` (`graph_path` removed). `AINR_ERR_ERB_FILE` became `AINR_ERR_ERB_TABLES` (-8). `AINR_ERR_FRAMES_PER_CALL` is returned only for N > 64; which N has a graph is the sample's `graph_io_dfn2.h`, keyed by (model, sr, fft, N, `mask_lookahead`), and each row names its graph file under the model directory, the board paths of before: `dfn2/nvt_model_<sr/1000>k_n<N>.bin`, `dfn2_lite/nvt_model_48k_n1.bin`, and `dfn2_l0/nvt_model_<sr/1000>k_n<N>.bin` for the `mask_lookahead` 0 model (no path before). The quantization folder is the sample's `SAMPLE_MODEL_DIR` (default `/mnt/sd/audio_model/16x16`); the SD-card files stay where they are.
- Removed: `ainr_init_from_erb_file`, `ainr_init_freq_from_erb_file`, `ainr_test.h`, `AINR_ERB_MATRIX_DIR`, `AINR_TEST_CATALOG`, the model IDs `*_ALT1` / `*_ALT2`, `dfn2_stream_init_from_erb_file[_ex]`, the pool-owned ERB storage and `-DDFN2_STREAM_NO_STDIO`. `DFN2_STREAM_LAYOUT_VERSION` 6 -> 7.
- `graph_io_expand()` refuses a row whose `file` is NULL or empty (`GRAPH_IO_ERR_ROW`). The stream Makefiles of AIAEC and `stream/ainr/bridge` lost their no-op `NO_STDIO` option, and every stream `audit-no-stdio` is the shared recipe of `lib/deps.mk` over the whole archive.
- `export_erb_matrix.py --runtime-bins` and `write_runtime_bins` are retired for DFN2 (DFN3 and GTCRN keep theirs); the pipeline example mains read the `fb_*.bin` file through `--erb`.
- Rebuild the samples: `stream/ainr/dfn2_erb_file.h` joins the customer headers, and `AiaecInfo` / `aiaec_init`'s info argument are gone on the AIAEC side.

### Board sample `uvc_ai_nr_stream.c` runs the `_freq` family

- The sample no longer resamples 16 <-> 48 kHz itself or calls the PCM `ainr_*` entries: a 16 kHz / fft 256 / hop 128 host runs its own `AcStft` / `AcIstft`, and `--ai-sample-rate` / `--ai-fft-size` choose the model grid (N = 1; default 48000 / 1024 through `AinrBridge`, 16000 / 256 directly in the full build). Delays and refusal rules are in `DeepFilterNet2/reference/grid.md`. The sample now also builds `stream/ainr/bridge/ainr_bridge.c`.
- A DFN2 step that fails (a refused block, a postprocess or bridge error) zeroes that hop and restarts the DFN2 side (model stream, analysis, and the synthesis or the bridge) instead of ending the run.

### `DFN2Prepost` is the per-frame level; `dfn2_stream` sequences the call

- The lib keeps `dfn2_prepost_pre_frame`, `_views`, `_validate_run`, `_post_frame`, `_post_frame_identity` and `_zero_state` and the model state they advance. It no
  longer includes `stream_run.h`, holds no per-call latch (`frame_open`, `prepared`, `valid_frames`) and no application or enhanced staging; the
  pre/post entry points of the previous interface (`pre_process_freq{,_dual}`, `pre_process_block_dual`, `block_input/output`, `frame_open`, `frame_finish`,
  `frame_bypass`, `frame_fail`, `post_process_freq`, `post_process_block`) and `dfn2_model_run_frame` are gone. The Python twin (`pipelines/dfn/dfn2_stage.py`) and
  the export scripts are unchanged: their comments still name the old C functions, which map to `post_frame_identity` (bypass), `validate_run` (finish) and `zero_state` (fail).
- `dfn2_stream` runs N `pre_frame` calls, one job, `validate_run` once, then N `post_frame` (or `post_frame_identity`) calls, holds the application-spectrum
  staging of the call, and returns `DFN2_STREAM_ERR_RANGE` (-2) from the `_freq` entries for a bin that is non-finite or beyond `DFN2_STREAM_BIN_LIMIT_BITS`
  (through `stream/common/stream_range.h`); `dfn2_stream_bins_in_range` and `ainr`'s own scan are gone. Outputs are bit-identical for every existing entry, grid and N.
- Pools shrink: 16 kHz / 256 N = 1 PCM 65,328 -> 63,152 B, freq_only 46,704 -> 45,552; 48 kHz / 1024 1/1 PCM 160,112 -> 151,792, freq_only 88,496 -> 84,272 (the
  `DFN2Prepost` 88,336 -> 79,984); lite 48 kHz PCM 99,728 -> 91,408. `DFN2_PREPOST_CARVE_VERSION` 13 and `DFN2_STREAM_LAYOUT_VERSION` 6 are unchanged.
- `tests/dfn2_lifecycle_driver.h` runs the old call shapes over the per-frame functions for the lib-only tests; `stream/ainr/dfn2/tests/lifecycle.c` holds the call gates,
  refused runs per tensor, the generation table and the warm-up hops.

### Blocks of N > 1 frames at `mask_lookahead` > 0

- A call is the newest N + 2 input frames and its heads are the frames T - N + 1 - M .. T - M (latency M + D as at N = 1). Every block is a job; the first block's first M heads
  are before the stream start, `post_frame` discards them while the clock is below M, and they come out as silence (only the accelerator's recurrent state has seen M more
  frames than at N = 1). `dfn2_model_io_ready_frames()` is N for N > 1 and M + 1 for N = 1; `dfn2_prepost_get_mem_size` and `ainr` no longer refuse the combination.
- The catalog gives `AINR_MODEL_ID_DFN2_FULL` and `_ALT2` a 48 kHz / 1024 N = 2 graph (the board graph file of that row); `AINR_MODEL_ID_DFN2_FULL_L0` keeps NULL paths and its own file.
- `stream/ainr/dfn2/tests/lookahead_blocks.c` compares the N > 1 stream with a one-frame reference of the same stateful stand-in, for M = 1, 2, D = 0, 1, N = 2, 3, 8, PCM and spectrum.

### `DFN2Prepost` stages the application spectrum once; `DFN2HopIO.action` replaces the integer job flag

- `spec_re` / `spec_im` hold the frames of a call (one slot per frame) and are what the enhance stage reads on every entry: the single entry, the dual entry and the block entry. The separate `apply_re` / `apply_im` arrays are gone. `dfn2_prepost_block_input()` returns the `spec_*` slots. Pool (host, bytes): 48 kHz / 1024 N=1 92,480 -> 88,336 (mask-only 32,096 -> 27,952); 16 kHz / 256 N=1 47,616 -> 46,544; 32 kHz / 512 62,656 -> 60,560; 16 kHz / 256 N=8 and 48 kHz N=4 shrink by one frame as well (131,680 -> 127,536 at 48 kHz N=4, pair 0/0). Output is bit-identical (the pool, grid, stream and `ainr` golden hashes did not change). `DFN2_PREPOST_CARVE_VERSION` stays 13 and `DFN2_STREAM_LAYOUT_VERSION` 6: this release already moves both.
- `DFN2HopIO.action` is a `StreamWorkAction` (`STREAM_WORK_SUBMIT` on a hop that opened a frame, `STREAM_WORK_BYPASS` on a hop with no job). The full text is in `pipelines/CHANGELOG.md`.

### DFN2 with `frames_per_call` > 1 takes one block per call, with no N - 1 hops of delay (`mask_lookahead` 0 only)

- `dfn2_prepost_pre_process_block_dual()` takes the N frames of a call at once (est and app, N * `n_bins` per plane), pushes them, opens one frame and returns 1; one job follows each block and `dfn2_prepost_post_process_block()` hands the N enhanced frames out with `*valid_frames` (the last ones of the block carry a spectrum; the first `D` frames of a stream do not). `dfn2_prepost_block_input()` / `_block_output()` expose the block's staging planes for zero-copy framing. The graph reads the call's N frames and the two before them (N + 2) and returns their N heads; head i is read from window slice i, as before.
- `dfn2_prepost_latency_frames()` is `L + D` for every N (it was `L + D + N - 1`): the output of a block stream is the N == 1 stream, hop for hop, with no shift (16 kHz / 256, N = 8: 200 of 200 hops identical, before the best shift was 7 hops; impulse response at the same hop as N == 1). `pre_process_freq{,_dual}` and `post_process_freq` return -1 at N > 1; a grid with `mask_lookahead` > 0 and N > 1 is refused by `get_mem_size` and init (a block's graph needs no frame beyond its own). Removed with it: the per-hop N > 1 path (`deliver`, `slot_emitted`, `slot_frame`, the N > 1 branch of the first-window handling) and the N-frame single-frame staging (`spec_re` / `spec_im` are one frame).
- `DFN2_PREPOST_CARVE_VERSION` 12 -> 13 (two arrays gone, the staging resized), `DFN2_STREAM_LAYOUT_VERSION` 5 -> 6 (the packet entries; the pool hash folds the prepost's). N == 1 is unchanged in behaviour: PCM and spectrum hashes of 14 stand-in streams (resets, failed runs, non-finite heads, full and mask-only, three lookahead pairs) are identical before and after. Pools (64-bit host): every N == 1 pool is 48 B smaller (mask-only 64 B), the N = 8 PCM product at 16 kHz / 256 is 139,376 B (was 148,480) and its spectrum product 137,264 B (was 137,360).
- `dfn2_stream_pre_process_packet` / `post_process_packet` and `_packet_freq_dual` / `_packet_freq` (with the `_mask_only` suffix macros) are the stream's packet entries; the per-hop entries return -1 at N > 1. `ainr.c` uses them for N > 1 and loses the pre-roll stash; `AinrInfo.queue_frames` is `L + D`.
- The catalog gains a model with `mask_lookahead` 0 and `df_lookahead` 0 at every grid, `AINR_MODEL_ID_DFN2_FULL_L0` (3): 16 kHz / 256 N 1 and 8 (the full model's graph files), 32 kHz / 512 (28 ERB bands, ERB file `fb_32000_28.bin`) N 1 and 4, 48 kHz / 1024 N 1 and 2. The 32 kHz and 48 kHz board paths are NULL (refused as an unlisted N until set); `AINR_TEST_CATALOG` gives them `test://` placeholders. `graph_io_dfn2.h` has the rows of 48 kHz N 2 and 32 kHz N 1 and 4 (shapes from random-weight exports; the 48 kHz N 1 row serves the `mask_lookahead` 1 and the 0 graph alike). The `df_lookahead` of the new rows is an assumption (0, as the 16 kHz row).
- Tests: `packet_equiv` (packet == N one-frame hops through PCM and spectrum entries on four grids, with a failed run, a non-finite head and a reset on packet boundaries; a wrong window slice is detected, and so is a mutated head order in the class), `test-ainr-blocks` (the same through the product API on the three N > 1 rows), `test_ainr_product` / `test_ainr_graph_io` for the new id, and `test_dfn2_frames_per_call_c.py` / `test_dfn2_runtime_grid.py` / `test_dfn2_port_order.py` follow.

### `dfn3_prepost_frame_finish` refuses a head beyond `DFN3_PREPOST_HEAD_LIMIT`

- `frame_finish()` refuses an `erb_mask` or `coefs` element with `|x| > DFN3_PREPOST_HEAD_LIMIT` (1.0e6, the same value and rule as `DFN2_PREPOST_HEAD_LIMIT`), like a non-finite one: the registered state is zeroed, the generation advances and the frame stays open for `frame_bypass()`. A finite head that large no longer reaches the enhanced spectrum. Heads within the limit are unaffected. `test_dfn3_stream` has a case (an `erb_mask` and a `coefs` element at 3e30 refused, one exactly at the limit accepted).

### The first `mask_lookahead` hops run no accelerator job; the stream has no tail and no trim

- `dfn2_prepost_pre_process_freq{,_dual}` and `dfn3_prepost_pre_process_freq` return 0 for the first `mask_lookahead` hops after init or
  reset (with `frames_per_call` 1) and open no frame; the generation does not move on them. The
  product `ainr_preprocess{,_freq}` returns an all-zero `StreamWork` (`action = STREAM_WORK_BYPASS`) with `AINR_OK` for such a hop and
  `ainr_postprocess*` is still called once. A sample skips the accelerator on BYPASS and posts `STREAM_RUN_NOT_STARTED`. Output is
  bit-identical; what changes is that the accelerator runs `mask_lookahead` times fewer per init or reset and the generation no longer steps on those hops (the entry on `DFN2Prepost / DFN3Prepost` below has the flow).
- `AinrInfo.trim_samples` and `AinrInfo.tail_zero_blocks` are removed (`AinrInfo` is 16 bytes on LP64, was 24); the output trails the input by
  `queue_frames + 1` hops and nothing is trimmed, padded or flushed. `AiaecInfo` carries the graph path only. Rebuild the library and every
  caller that includes `ainr.h` together. The full text is in `pipelines/CHANGELOG.md`.

### `ainr_bridge`: a host block with a non-finite or enormous bin, and a model frame the resamplers inflate, no longer wedge the hop

`ainr_bridge_begin` returns -1 with the bridge idle when a bin of either host spectrum is non-finite or beyond `AINR_BRIDGE_BIN_LIMIT_BITS` (2^68, new in `ainr_bridge.h`; the 2^63 bound of a model that scales its spectra by 1/32). `ainr_bridge_model_begin` closes a 48 kHz frame with a bin beyond the same limit with a zero `out_spec` instead of handing it out, and fetches the next one, so the caller's model never sees it and no hop is left half-open. Before, bins under the host-side bound (in phase over the grid, about 1.5e20 at 16 kHz / 256) could reach the model grid above 2^63 after the resamplers and windows, the model's refusal left the bridge frame open, and every later hop of `DfnHop` or `DfnRateBridge` returned -1 or -2 until a reset; `DfnRateBridge` took a NaN or 1e30 bin the same way. The frames that carry such a block (a few hops) come out silent; every other frame is unchanged, and a stream within the limit is bit-identical. `dfn_hop_begin` calls `ainr_bridge_begin` only (its own copy of the bin check is removed). Tests: `stream/ainr/bridge/tests/test_ainr_bridge.c` (`run_range_grid`), `pipelines/dfn/tests/test_dfn_hop.c` and `test_dfn_rate_bridge.c` (`run_range`), each failing without the `model_begin` check.

### ERB tables are checked once, in `dfn2_erb_tables_valid()`, wherever an instance takes them

`dfn2_prepost_init_ex`, `dfn2_prepost_set_erb_matrices`, `dfn2_stream_init*` (memory and file mode) and `dfn_res_stage` (and so `DfnHop` and `DfnRateBridge`) refuse a forward table with a NaN, an Inf or a negative entry and an inverse table with an entry outside [0, 1]; the partition rule (every bin sums to exactly 1.0f, band ascending) is unchanged. Before, memory mode checked only the partition sum: a NaN forward table reached the accelerator's features on every hop, and an inverse bin of `1e30 + -1e30 + 1` gave a gain of 1e30; `dfn2_prepost_set_erb_matrices` checked nothing. The two private partition loops of `dfn2_stream.c` and `dfn_res_stage.c` are gone. The exporter's tables (`export_erb_matrix.py`) and every shipped `fb_*.bin` satisfy the rule, so no accepted table changes. Tests: `stream/ainr/dfn2/tests/erb_partition.c` (two inverse kinds with exact sum 1.0f and three forward kinds, per grid), `AINR/tests/test_dfn2_prepost_c.py` (`erb_tables`), `test_dfn_res_stage.c`.

### `dfn2_prepost_frame_finish` refuses a finite head that overflows the enhanced spectrum

`erb_mask` and `coefs` elements beyond `DFN2_PREPOST_HEAD_LIMIT` (1e6, new in `dfn2_prepost.h`; a sigmoid mask is at most 1) are refused like a non-finite head: the registered state is zeroed, the generation advances and the frame stays open for `frame_bypass()`. Before, a finite mask of 3e38 passed, the gain times the spectrum overflowed, and `dfn2_stream_post_process_freq`, `DfnHop` and `DfnResStage` returned a spectrum with non-finite bins as a normal frame (the PCM entries saturated it). `alpha` needs no bound (the enhance stage clamps it). No layout, pool size or carve change; the output of every accepted frame is unchanged. Test: `AINR/tests/test_dfn2_prepost_c.py` (`huge_head`: 3e38, twice the limit and exactly the limit on both tensors). `pipelines/dfn/tests/test_dfn_hop.c` no longer relies on a huge mask reaching the output: the library refuses it, so the output stays finite with and without `check_finite`. `dfn3_prepost_frame_finish` is unchanged and still checks finiteness only.

### `4ch_aec_bf_dfn_res` clears only its own synthesis on an upstream hard reset (direct path), at the hop the frame reaches it

On a lane's post-chain reset the direct (48 kHz) path of `pipelines/4ch/aec_bf_dfn_res/main.c` no longer calls `dfn_hop_reset()` (which restarted the whole DFN: stream, model state, synthesis, output spectrum, and with it `queue_frames` hops of output). It delays the event by `dfn_hop_lookahead_frames()` hops through a per-hop shift register that starts at 0 and calls `ac_istft_reset()` on the hop's `AcIstft` just before the frame built on the event hop is pushed, the rule `mono_aec_dfn_res` already followed; DFN2 keeps running and its generation does not move. The refused-call path still resets everything and also clears the shift register. The bridge path is unchanged (`ainr_bridge_reset_synthesis()` on the event hop). The rule text of `ainr.h` (direct caller: block `t + (queue_frames - (N - 1))`, N = 1 here) gained the bridge half, and the DFN2 manual page states it. `test_4ch_dfn.c` runs an array reset at 48 kHz against the hand-written chain restarted the same way, bit for bit, with three planted defects (clear on the event hop, no clear, the old whole-hop reset) that it must report.

### The DFN2 product and the desktop pipelines read the run status of `stream_run.h`; the library zeroes its side and advances the generation for a failed run

`ainr_postprocess{,_freq}(ctx, run_status, ...)` (the parameter was `infer_status`) passes the status to `dfn2_stream_post_process{,_freq}`, which closes the frame by it: 0 commits (a refused commit is a bypass after the library zeroed and advanced), `STREAM_RUN_NOT_STARTED` leaves the registered state and the generation alone, any other value zeroes the registered state and advances the generation by one (`dfn2_prepost_frame_fail`). Before, any non-zero status was a plain bypass that left the generation unchanged and the sample kept its own "recovery pending" flag; now the sample zeroes the device state only when `StreamWork.state_generation` differs from its value at the last zeroing. The first `mask_lookahead` hops after init or reset carry no job and do not move the generation (see the first entry).

`pipelines/dfn` follows: `dfn_hop_infer()` and `dfn_res_stage_infer()` return `STREAM_RUN_NOT_STARTED` when no model callback is set (they returned -1); `dfn_hop_end()` and `dfn_rate_bridge_finish()` close a frame the caller took and left open with `STREAM_RUN_FAILED` and a frame never fetched with `STREAM_RUN_NOT_STARTED`; `dfn_res_stage_end()` closes through the same three-way. The two desktop `run_accelerator()` stubs return `STREAM_RUN_NOT_STARTED`. A model callback that fails before the accelerator starts should return `STREAM_RUN_NOT_STARTED` too; any other non-zero value costs one state zeroing. The identity path of the examples (no model) therefore keeps `dfn_hop_state_generation()` at `1 + M`.

A source that includes `stream_run.h` needs `-I stream/common`. Tests: `test_ainr_state_generation.c` (a run-status table next to a NOT_STARTED twin, both families, N = 1 and 8, one warm-up grid), `test_ainr_dfn2.c` (failure recovery), `test_dfn_res_stage.c`, `test_dfn_rate_bridge.c`, `test_dfn_hop.c`, `test_dfn_stream_equivalence.c` (a "model ran nothing" scenario). No layout version changed.

### `ainr.h` uses the shared `StreamWork` (`stream/common/stream_run.h`); `AinrWork` and its tensor types are gone

`ainr_preprocess()` and `ainr_preprocess_freq()` take a `StreamWork *`; `AinrWork`, `AinrTensorIn`, `AinrTensorOut`, `AINR_MAX_INPUT_TENSORS` and `AINR_MAX_OUTPUT_TENSORS` are removed, with no alias (`StreamTensorIn`, `StreamTensorOut`, `STREAM_WORK_MAX_INPUTS`, `STREAM_WORK_MAX_OUTPUTS` replace them). The extra field is `action`: `STREAM_WORK_SUBMIT` for a DFN2 block with a job, `STREAM_WORK_BYPASS` (an all-zero work) for a hop without one; every other field, count and shape is as before. `StreamWork` is larger than `AinrWork` (the shared arrays hold five inputs and three outputs), the same in the full and the lite archive. A caller rebuilds against `stream_run.h`, which sits in `stream/common` beside `stream_mem.h`. The `graph_io_fits()` bounds a sample passes become `STREAM_WORK_MAX_INPUTS` / `STREAM_WORK_MAX_OUTPUTS`. No numerics changed.

### DFN2 ERB file loader: the file must end after the two tables and the forward table must be finite

`dfn2_stream_init_from_erb_file[_ex]` and so `ainr_init*` refuse (`AINR_ERR_ERB_FILE`) a file with bytes after the forward and inverse tables or with a NaN / infinite forward value; before, a NaN forward value loaded and reached the accelerator's inputs on every hop. Init-time check only: numbers, pool sizes, descriptors and layout versions unchanged. Every exporter output and shipped `fb_*.bin` copy found here still loads.

### DFN2 file mode: one chunked ERB loader for both entry families

`dfn2_stream_init_from_erb_file[_ex]` without `freq_only` (so `ainr_init()` and `ainr_init_from_erb_file()`) reads the inverse ERB table 64 floats at a time into band-major order, as a `freq_only` context does, and no longer carves a table-sized load scratch: the PCM pools are `n_bins * n_erb * 4` bytes smaller (`ainr_get_mem_size()` at 48 kHz / 1024 361,392 -> 295,728 B, mask-only 301,024 -> 235,360 B, 16 kHz / 256 103,696 -> 91,312 B). `DFN2_STREAM_LAYOUT_VERSION` 4 -> 5. Outputs are bit-identical; memory mode and the `_freq` pools are unchanged. Board samples on the PCM family size their pool at run time and only need a rebuild.

### `DFN2StreamConfig.freq_only`: spectrum-only stream contexts without the PCM half

A stream built with `freq_only` set holds the `DFN2Prepost` (and, in file mode, the two ERB tables) and no FFT, STFT / ISTFT, PCM scratch or ERB load scratch; only the `_freq` entries run on it. The `_freq` family of `ainr` and the pool plan of the desktop DFN2 pipelines use it: `ainr_get_mem_size_freq()` at 48 kHz / 1024 is 232,320 B (was 369,600), the model stream of the pipelines 92,688 B (was 164,304). `DFN2_STREAM_LAYOUT_VERSION` is 4. Outputs are bit-identical and every PCM pool is unchanged; sizes, evidence and tests are in `pipelines/CHANGELOG.md`.

### The desktop DFN2 pipelines call `dfn2_stream_*_freq` (memory mode) and `AinrBridge` directly

`pipelines/dfn/dfn_hop.h` / `dfn_hop_pool.h` and the two example mains (`mono_aec_dfn_res`, `4ch_aec_bf_dfn_res`) are now callers of `stream/ainr/dfn2` (`dfn2_stream_get_mem_size()`, `dfn2_stream_init_ex()` with caller ERB matrices, `dfn2_stream_pre_process_freq_dual()`, `dfn2_stream_post_process_freq()`, `dfn2_stream_reset()`, `dfn2_stream_set_atten_lim()`, `dfn2_stream_state_generation()`) and of `ainr_bridge_*`, instead of `DfnResStage` / `DfnRateBridge`. No change to `stream/ainr`, `lib/ainr`, `ainr.h` or any pool or layout version here: `dfn2_stream.c` and `ainr_bridge.c` are additionally compiled into the pipelines' archives (`libaudio_pipeline_dfn.a`, `libdfn_res_stage.a`; with `-DDFN2_STREAM_NO_STDIO` under `NO_STDIO=1`). Output is bit-identical to the stage path at SIMD=1 / 0 and mask-only; the DFN tail of those examples grows by 71,600 B (bridge) / 71,648 B (48 kHz host), since the stream's memory-mode pool (164,304 B at 48 kHz / 1024) also holds the analysis and synthesis of its PCM entries. Details in `pipelines/CHANGELOG.md`.

### New `stream/ainr/bridge` (`AinrBridge`): the 8 / 16 kHz host to 48 kHz model sample-rate bridge, without a model inside

`ainr_bridge.{h,c}` carries the signal path that `pipelines/dfn/dfn_rate_bridge.c` used to own (host-grid WOLA, resamplers, 48 kHz analysis and synthesis, FIFOs, prefill, added delay); the caller runs any 48 kHz / 1024 model (`dfn2_stream_*_freq`, `ainr_*_freq`, DFN3) between `ainr_bridge_model_begin()` and `ainr_bridge_model_end()`. The configuration carries `lookahead_frames` only. No change to `lib/ainr`, `ainr.h` or any DFN2 pool; `dfn_rate_bridge` in `pipelines/dfn` is an adapter over it with identical output (details in `pipelines/CHANGELOG.md`). Page: `docs/html/models/dfn2/reference/bridge.html`.

### `dfn2_stream` init refuses an inverse ERB table that is not a partition of unity

`dfn2_stream_init[_ex]` and `dfn2_stream_init_from_erb_file[_ex]` (and so `ainr_init*`, `AINR_ERR_ERB_FILE`) return NULL for an `erb_inv` whose bins' band weights do not sum, band-ascending in float32, to exactly 1.0f, the rule `export_erb_matrix.py` applies before it writes and `dfn_res_stage.c` applies at `get_mem_requirements()`. Pool size, descriptor and `DFN2_STREAM_LAYOUT_VERSION` are unchanged. Every ERB matrix the exporter writes for the shipped and test grids (48k/1024/32, 16k/256/24, 32k/512/28, 16k/512/24 and /32, 8k/256/24; from the checkpoints `dfn2_best.pth` and `dfn2_last.pth` too) passes with deviation 0. The stand-in tables of the stream and ainr tests are partitions now. Details and the equivalence test against `DfnResStage` are in `pipelines/CHANGELOG.md`.

### No `_Static_assert` in `lib/ainr`, `stream/ainr` and the AINR tests; the ainr `_spec` family retired

No numerics changed (every printed digest is identical at SIMD=1 and SIMD=0; the objects of the libraries are byte-identical). The size, alignment and descriptor-field pins of `DFN2/DFN3PrepostMemReq`, `GTCRNProcessMemReq`, `RNNoiseMemReq`, `DFN2/DFN3ModelIoDescriptor` and the `DFN2StreamMemReq` are run-time checks in `tests/test_c_prepost.c`, `tests/test_dfn3_stream.c`, `RNNoise-ERB/test/test_rnnoise_features.c` and `stream/ainr/dfn2/tests/pool_size.c`; the three embedded C drivers of `test_dfn2_mask_only_c.py`, `test_dfn2_prepost_c.py` and `test_dfn2_frames_per_call_c.py` check theirs in `main`. The DFN2/DFN3 descriptor field lists keep only the external list that `default()` and `validate()` use (the six interior fields are documented in the header). `ainr_*_spec` and `AinrSpecCtx` are removed: analyse with `AcStft` and use `ainr_*_freq` with E == P (bit-identical output, same `_freq` pool). Full list and evidence: `pipelines/CHANGELOG.md`.

### Write-only accessors, backend names and `DFN3Model.reset` removed; DFN3/RNNoise/DFN2 helpers made static

No numerics changed (the `test_c_prepost`, `test_nn_chains`, `test_dfn3_stream` and RNNoise SIMD digests are identical to the previous tree at SIMD=1 and SIMD=0; `pytest AINR/tests AINR/RNNoise-ERB` is green). Full list, layout figures and the NR/AEC pool re-measurements: `pipelines/CHANGELOG.md`, same date.

- **Removed.** `dfn2_prepost_hop_size/_num_bins/_model_lookahead_frames/_layout_version`; `dfn3_prepost_hop_size/_num_bins/_grid/_model_lookahead_frames/_layout_version`; `dfn2_simd_backend`, `dfn3_simd_backend`, `gtcrn_simd_backend`, `rnnoise_simd_backend` (test banners print `SK_NEON_BACKEND_NAME`); `dfn3_grid_status_text`, `rnnoise_grid_status_text`, `rnnoise_erb_window_elements`, `rnnoise_spec_window_elements`. Use `grid->hop`, `grid->n_bins`, `dfn2_prepost_latency_frames(grid)`, `grid.output_delay`, `RNNOISE_MODEL_INPUT_FRAMES * n_bands` and `* 2 * spec_bins` instead.
- **`DFN3PrepostOutputs`** loses `gru_hidden_elements` and `df_convp_window_elements` (arm64 64 to 48 B), **`DFN3Model`** loses `reset` (32 to 24 B); both are caller-stack structs, no pool or version constant changes. A positional `DFN3Model` initialiser must drop the `reset` slot.
- **Static now.** `dfn2_model_io_push_erb_window/_push_spec_window`, `dfn3_model_io_push_erb_window/_push_spec_window/_validate_arrays`, `dfn3_norm_alpha`, `dfn3_apply_atten_lim`, `rnnoise_norm_alpha`, `rnnoise_grid_validate`.
- **Tests.** `test_dfn3_prepost_c.py` loses the three accessor tests and the `_Outputs` ctypes fields; `dfn_pairs.py` prints `-` as the DFN3 status text; the DFN2/DFN3 chain tests hash `grid.hop`, `grid.n_bins` and `dfn2_prepost_latency_frames(&grid)` where they hashed the accessors (digests unchanged).

### stream/ainr tests: the DFN2 rows' state count is compared with the library

- `stream/ainr/tests/test_ainr_model_io.c` checks every accepted row's state count against `dfn2_model_io_descriptor_default().state_tensor_count` (full: 2, mask-only: 1). A row with a wrong count passed before this check and fails with it. No library change.

### Tests: shared stand-in schedule, two dead macros

- `tests/chain_standin.h` holds the generator, digest, spectrum maker and stand-in model schedule that `tests/test_nn_chains.c` and `tests/dfn2_runtime_grid_chain.c` each carried as an identical copy. Printed digests are unchanged (SIMD 1 and 0).
- `tests/dfn2_test_grid.h` loses `DFN2_WIN_LEN` and `DFN2_OVL_LEN` (the second had no reader, the first only fed it).

### stream/ainr/dfn2: the PCM stream accepts frames_per_call > 1

- `dfn2_stream_get_mem_size()`/`init`/`init_ex` no longer refuse `grid.frames_per_call != 1`
  (`cfg_valid()`'s check is gone); any N in [1, 64] now sizes and builds a pool, exactly as
  `dfn2_grid_make()` already allowed at the grid level. No struct layout changed (the pool
  already scaled with N through `dfn2_prepost_get_mem_size()`, and `build_flags_hash` already
  folded `frames_per_call` in), so no version bump.
- `DFN2HopIO` gains a job flag (now `action`, `STREAM_WORK_SUBMIT`): SUBMIT means `inputs`/`outputs` are open and the accelerator must run
  this hop (always true when N == 1, matching every prior hop exactly); BYPASS means N > 1 and this
  hop has no job -- `inputs`/`outputs` are stale, skip straight to `post_process`. `pre_process`
  now reads whatever `dfn2_prepost_pre_process_freq()` actually returns (0 or 1) instead of
  treating any non-1 return as a contract error, and only opens a frame on 1.
- `post_process` now runs every hop regardless of whether that hop had a job (it drains one hop
  of PCM from whatever the last job computed either way), calling `frame_finish`/`frame_bypass`
  only when a frame is actually open. `DFN2Stream` splits what used to be one `open` flag into
  `open` (a `DFN2Prepost` frame needs finishing) and `pending` (a `pre_process` without its
  matching `post_process` is outstanding) -- for N == 1 the two always flip together, so this is
  not a behavior change for existing N == 1 callers beyond adding the always-true job check at their call site.
- One function body each (`pre_process`/`post_process`), no `#ifdef`, no separate N-aware file:
  the N == 1 case is a strict special case of the general N-hop cadence, not a different code
  path. `frames_per_call` is a run-time `DFN2Grid` field everywhere else in this codebase (unlike
  `DFN2_MASK_ONLY`, a real build-time variant); gating it with a stream-level build macro would
  have been the one inconsistent case.
- `tests/smoke_dfn2_stream.c` now runs the full init/hop-loop/reset cycle twice per build
  (N=1, N=4), cross-checking `io.action` against the documented cadence
  (`AINR/DeepFilterNet2/reference/multiframe.md`) and the total accelerator-job count, not just
  that it doesn't crash.
- Docs: `docs/html/models/dfn2/index.html` and `reference/core.html` updated (the per-hop
  walkthrough there is still the N=1 case specifically; it links out to the N>1 contract instead
  of being redrawn for it). Two unrelated stale version numbers found while touching these pages
  (`DFN2_PREPOST_CARVE_VERSION` still read 11 in two places `pipelines/tests/test_doc_layout_versions.py`
  doesn't scan) fixed to 12 in passing.
- Verified: `make -C stream/ainr/dfn2 test` (default, `SIMD=0`, `MASK_ONLY=1`, `NO_STDIO=1`) and
  `audit-no-stdio` all exit 0; `pipelines/tests/test_doc_layout_versions.py` passes.

### DFN2Grid / DFN2GridSpec: the feature normaliser and the FFT scale become fixed, not run-time

- `DFN2GridSpec` and `DFN2Grid` lose the seven `config.ini [feature]` normaliser fields
  (`erb_norm_tau_sec`, `erb_norm_init_lo_db`, `erb_norm_init_hi_db`, `erb_norm_scale_db`,
  `spec_norm_tau_sec`, `spec_norm_init_lo`, `spec_norm_init_hi`); `DFN2Grid` also loses
  `stft_scale` / `stft_unscale`. They were already identical for every shipped grid (a new
  checkpoint needing different values is a new build of `dfn2_grid.h`, not a run-time choice),
  so they become fixed constants `DFN2_ERB_NORM_TAU_SEC`, `DFN2_ERB_NORM_INIT_LO_DB`,
  `DFN2_ERB_NORM_INIT_HI_DB`, `DFN2_ERB_NORM_SCALE_DB`, `DFN2_SPEC_NORM_TAU_SEC`,
  `DFN2_SPEC_NORM_INIT_LO`, `DFN2_SPEC_NORM_INIT_HI` plus two new inline helpers,
  `dfn2_stft_scale(n_fft)` / `dfn2_stft_unscale(n_fft)`, replacing the two removed grid fields
  with the same numeric result. `DFN2Grid` keeps `erb_norm_alpha` / `spec_norm_alpha` (the EMA
  coefficients derived from the now-fixed tau and the grid's own sample rate and hop).
- `DFN2_GRID_ERR_ERB_NORM` (-12) and `DFN2_GRID_ERR_SPEC_NORM` (-13) merge into one
  `DFN2_GRID_ERR_NORM_ALPHA` (-12); -13 is now permanently unassigned, like -8. The only way
  left to hit it is a sample rate whose fixed-tau EMA alpha rounds to exactly 0.0 or 1.0 in
  float32 -- the seven settings are no longer caller-supplied, so there is nothing left to
  corrupt at the spec level. `DFN2_PREPOST_CARVE_VERSION` bumps 11 -> 12.
- DFN3, RNNoise-ERB and the other AINR/AIAEC models are unchanged (their own, separate grid
  structs happen to share some of these field names, which is not shared state).

### stream/ainr/dfn2: file-loader merge, comment trim

- `dfn2_stream_erb_file.c` and `dfn2_stream_internal.h` are gone, folded into `dfn2_stream.c`:
  the file-loader entry points (`dfn2_stream_init_from_erb_file[_ex]`) are now guarded by
  `-DDFN2_STREAM_NO_STDIO` instead of living in a separate translation unit; `NO_STDIO=1` compiles
  them out rather than dropping a second `.o` from the archive. `audit-no-stdio` is unchanged in
  effect. `DFN2_STREAM_LAYOUT_VERSION` bumps 1 -> 2 (the dead `heap_base` field is also dropped
  from `DFN2Stream`, on top of the grid shrink above). `stream/aiaec/deepvqe_s` and
  `stream/aiaec/ulcnet` keep their existing internal-header split (a different, model-specific
  decision, not touched here).
- Comment pass across `stream/ainr/dfn2`, `stream/aiaec/deepvqe_s`, `stream/aiaec/ulcnet` and
  `stream/common`: dropped development-process narration ("confirmed:", "mirrors the board
  sample exactly") and condensed contract comments to the essential behavior, verified
  comment-only via `cc -E -P`.

### AI model libraries: run-time grid, caller memory, frequency domain only, application-owned state and ERB matrices

- Run-time grid for all four libraries. `dfn2_grid_make(&grid, const DFN2GridSpec *spec)` replaces the six-value form; the spec also
  carries `df_order` (1..16), `frames_per_call` (1..64) and the seven normaliser settings of `config.ini [feature]`
  (`erb_norm_tau_sec`, `erb_norm_init_lo_db`, `erb_norm_init_hi_db`, `erb_norm_scale_db`, `spec_norm_tau_sec`, `spec_norm_init_lo`,
  `spec_norm_init_hi`); `dfn2_norm_alpha()` takes the tau as a float. New status codes `DFN2_GRID_ERR_DF_ORDER` (-10),
  `_FRAMES_PER_CALL` (-11), `_ERB_NORM` (-12), `_SPEC_NORM` (-13); `DFN2_GRID_ERR_CAPACITY` and every `DFN2_MAX_*` capacity are gone (-8
  stays unassigned), and so are `DFN2_DF_ORDER`, `DFN2_FRAMES_PER_CALL` (make knob, link symbol, `DFN2_MULTI_FRAME_HOST`), the
  normaliser macros and `dfn2_norm_starts[]`, the `DFN2_MODEL_GRU_*`, `DFN2_MODEL_*_GRU_LAYERS`, `_ENCODER_CHANNELS` and `_DF_PATHWAY_WINDOW` state shapes and the ring-suffixed variant symbol
  (`DFN2_REQUIRE_VARIANT_LINK()` stays and checks `-DDFN2_MASK_ONLY` only). DFN3 gets the same object (`DFN3GridSpec`, `DFN3Grid`,
  `dfn3_grid_make()`, `dfn3_norm_alpha()`) in place of the `DFN3_*` geometry macros; its lookahead pair is now two spec fields, so
  the `DFN3_MASK_LOOKAHEAD` / `DFN3_DF_LOOKAHEAD` make variables, the `dfn3_lookahead_mask<M>_df<D>` link symbol and
  `DFN_PAIR_CFLAGS` are gone (a pair of another model is refused at run time; the only compile-time DFN3 pair is the test preset in
  `tests/test_dfn3_stream.c`). GTCRN (`GTCRNGridSpec`: `n_fft`, `erb_low_bins`, `erb_high_bands`) and RNNoise-ERB (`RNNoiseGridSpec`)
  get theirs; the `GTCRN_*` / `RNNOISE_*` geometry and normaliser macros are fields of the grid (GTCRN's sample rate is not one:
  it is a 16 kHz model).
- Caller memory for all four: `*_get_mem_size(cfg, &req)` -> memory -> `*_init()` / `_init_ex()`. GTCRN is now a pool-based class
  (`GTCRNProcess`, `gtcrn_process_config_defaults()`, 32-byte `GTCRNProcessMemReq`), RNNoise-ERB too (`rnnoise_init()`, 24-byte
  `RNNoiseMemReq`); `dfn2_state_init()`, `dfn3_state_init()` and the model-I/O `_init()` take a block and its size. The class pools no
  longer carry the framing, FFT, window or recurrent state: the DFN2 pool at the shipped 48 kHz test grid, pair 1/1 (64-bit host)
  goes 219,648 -> 92,608 bytes and the DFN3 pool 219,472 -> 90,384; GTCRN is 3,328 and RNNoise-ERB (16000/512, 22 bands) 5,600.
  `DFN2_PREPOST_CARVE_VERSION` 9 -> 11, `DFN3_PREPOST_CARVE_VERSION` 8 -> 9, new `GTCRN_PROCESS_CARVE_VERSION` 1 and
  `RNNOISE_CARVE_VERSION` 1; the layout versions (DFN2 8 / 9, DFN3 9, GTCRN 8, RNNoise 1) are unchanged.
- Frequency domain only. The time-domain entries and modes (`DFN2_IO_TIME` / `_IO_FREQ`, `io_mode`, `dfn2_prepost_pre_process()` /
  `post_process()` and the DFN3 twins), `*_framing_config()`, `*_analysis()` / `*_synthesis()` and the `fft` / `window` / `istft`
  config fields are removed; `rnnoise_synthesis()` becomes `rnnoise_apply_gains()` (the gain and the `sqrt(n_fft)` scale in place, no
  inverse FFT). The application runs audiolib's `AcStft` / `AcIstft` with the framing each header states (DFN2/DFN3 and RNNoise-ERB:
  `spec_scale = grid.stft_scale`; DFN2/DFN3 `ispec_scale = grid.stft_unscale`; GTCRN scales 1.0).
- Recurrent state belongs to the application. `GTCRNModelState`, `RNNoiseModelState` and their `*_state_*` functions are removed. A
  float host registers (pointer, element count) pairs in the config (`gru_hidden` / `df_convp_history`, `state[8]` by `GTCRNStateId`,
  `h1` / `h2` / `h3`); the library zeroes and finite-checks them. A board registers nothing and keeps the state in its accelerator;
  the state generation (`dfn2_prepost_state_generation()`, `dfn3_prepost_state_generation()`, `gtcrn_process_state_generation()`,
  `rnnoise_state_generation()`) tells it when to reload quantized zeros.
- Renames: `dfn2_prepost_frame_inputs()` / `_commit()` / `_skip()` -> `_frame_open()` / `_frame_finish()` / `_frame_bypass()` (DFN3
  likewise); `dfn2_compose()` / `dfn2_compose_stream()` -> `dfn2_enhance_spectrum()` / `dfn2_enhance_spectrum_stream()` (DFN3
  likewise). The same renames apply to the Align-ULCNet and DeepVQE-S classes of AIAEC.
- ERB matrices belong to the application. DFN2, DFN3, GTCRN and RNNoise-ERB take them as two borrowed `const float *` (forward
  bin-major `[n_bins][n_erb]`, inverse band-major `[n_erb][n_bins]`, float32; GTCRN: the high-band part, `[erb_high_bins][erb_high_bands]`
  and its transpose) in the config, and DFN2, DFN3 and GTCRN also through `*_set_erb_matrices()`; no library reads a file and the
  application keeps the matrices alive while they are used. RNNoise-ERB's compiled-in tables are removed (`rnnoise_tables_gen.h`,
  `gen_rnnoise_tables.c`, `-DRNN_TABLES_PORTABLE`, the two-layer drift guard); its config takes `erb_fwd` / `erb_inv`, and
  `make -C AINR/RNNoise-ERB test-tables` checks the matrices against an independent recomputation in C.
- The spec normaliser's start values (`spec_norm_init_lo` .. `spec_norm_init_hi`; DFN2, DFN3, RNNoise-ERB) are held between the two
  configured ends: with a span wide enough to cancel in float (1.0 to 1e-8) the last bin used to start at 0. The values of the shipped
  endpoint pairs are unchanged bit for bit (checked for 2 .. 4096 bins); the C tests build both orderings of a wide span and read the
  seeds after init and after reset.
- Integration examples (`GTCRN/README.md`, `RNNoise-ERB/README.md` and their usage pages): the GTCRN accelerator callback receives the
  registered state buffer; the RNNoise example synthesises the spectra that precede the first feature window with unit gains, so the first
  output hop has its overlap term.
- Tests: the DFN2 and GTCRN chain digests (`make -C AINR test-simd`) equal the ones before the change, NEON and scalar alike; the
  DFN3 shipped stream digest is `5b831894`; `make -C AINR test-pairs` runs 915 tests. Cases of retired modes (time mode, capacities,
  link variants, build-time pairs) are retired or replaced; pool bytes and hash are pinned against an independent Python layout
  mirror. Not run: a board, an ARM32 build, ASan.

### DFN2Prepost / DFN3Prepost: the first `mask_lookahead` hops have no frame and run no job

- With `frames_per_call` 1 and `mask_lookahead` M >= 1 (DFN3: its `mask_lookahead`), `*_prepost_pre_process_freq()` / `_dual()` returns 0
  for the first M hops after init or reset and 1 from then on. A 0 hop opens no frame, runs no accelerator job and does not move the
  state generation; the enhance clock advances without heads. On a 1 the application runs `frame_open`, the accelerator,
  `frame_finish` (`frame_bypass` on failure); every hop then runs `post_process_freq` and the synthesis push, with no `valid`
  branch. `frame_open()` on a 0 hop returns -1 (no frame is open), and `*_prepost_reset()` restarts the count of M hops.
  `dfn2_model_run_frame()` / `dfn3_model_run_frame()` wrap `frame_open`, `infer()` and `frame_finish` for a hop that returned 1.
- The audio is bit-identical for every grid and every M / D pair: the first real frame starts from the zero state the registration
  holds. The state generation is 1 after init, plus one per reset and per refused commit. The post stage is unchanged: `valid` is 0 and
  the spectrum all zero for the first M + D hops, so with an `AcIstft` in `AC_OLA_ACCUMULATE` mode (the default) the application may
  push the synthesis on every hop without looking at `valid`. The output trails the input by M + D + 1 hops for DFN2 and by
  `output_delay` + 1 hops for DFN3; the tail is drained by pushing zero hops while the accelerator keeps running.
- Unchanged: `frames_per_call` > 1 (the earlier hops still return 0, then one call every N frames) and M = 0 (every hop has a frame);
  no symbol, struct size or `DFN2_PREPOST_CARVE_VERSION` (11) / `DFN3_PREPOST_CARVE_VERSION` (9) change. The words "compose" and "composed" are gone from the DFN2 / DFN3
  public headers and READMEs (the Python `compose()` and `--dfn-compose` identifiers stay); the board samples call `fetch_heads`.
- Tests: a 0 hop leaves the frame closed and the generation alone, `frame_open()` on it is refused, the next real frame sees the inputs
  it saw before; the chain digests and the DFN3 stream digest (`5b831894`) are unchanged. The pipelines side is in `pipelines/CHANGELOG.md`.

### DFN2 grid is a run-time value (`DFN2Grid`, `dfn2_grid.h`)

- The DFN2 C library holds no grid. `DeepFilterNet2/dfn2_grid.h` defines `DFN2Grid` (`sample_rate n_fft hop n_bins n_erb df_bins
  mask_lookahead df_lookahead df_history ring erb_norm_alpha spec_norm_alpha stft_scale stft_unscale`) and
  `dfn2_grid_make(&grid, sr, n_fft, n_erb, df_bins, mask_lookahead, df_lookahead)`: the application builds the grid from the six
  values its trained model fixes and passes it to every object it creates, so one binary runs any grid within the compile-time
  capacities. Also new: `dfn2_grid_validate()`, `dfn2_norm_alpha(sr, hop, tau)` and `dfn2_grid_status_text()`.
- The macros the library used to carry are gone: `DFN2_SR`, `_N_FFT`, `_N_BINS`, `_WIN_LEN`, `_HOP_LEN`, `_OVL_LEN`, `_N_ERB`,
  `_DF_BINS`, `_ERB_NORM_ALPHA`, `_SPEC_NORM_ALPHA`, `_ANALYSIS_SCALE`, `_NORMALIZED_STFT_SCALE` / `_UNSCALE`, `_MASK_LOOKAHEAD`,
  `_DF_LOOKAHEAD`, `_DF_RING*`, `_DF_HISTORY`, `_GRID_KHZ`, `_GRID_IS_SHIPPED`, `_GRID_HEADER`. They are fields of `DFN2Grid`. Product
  code (the library, the pipeline objects, the example mains, the board samples) has no build-time way to choose a grid: it takes the
  `DFN2Grid` from its caller or builds one with `dfn2_grid_make()`. The presets (`-DDFN2_GRID_KHZ=16|32|48`) and the explicit selectors
  live only in the two test headers (`AINR/tests/dfn2_test_grid.h`, `pipelines/dfn/tests/dfn_test_grid.h`), which give the test programs
  the macros for their fixed arrays and a `const DFN2Grid *`.
- Derived by formula: `hop` = n_fft/2, `n_bins` = n_fft/2 + 1, `stft_scale` / `stft_unscale` = float32 1/sqrt(n_fft) and sqrt(n_fft),
  both alphas = `train.py` `make_norm_alpha(sr, hop, tau = 1.0)` (a model trained with another tau overwrites the two fields),
  `df_history` = `DF_ORDER` - df_lookahead - 1, `ring` = max(`DF_ORDER`, mask + df + 1) (mask-only mask + 1). Validity: sr > 0; n_fft a
  power of two in [16, 8192]; n_erb a positive multiple of 4 with `2 * n_erb <= n_bins` (checked without overflow: `n_erb` 1 << 30 and
  0x7ffffffc are refused cleanly, UBSan included); df_bins in [2, n_bins) (up to n_bins mask-only); mask_lookahead in [0, 2];
  df_lookahead in [0, `DF_ORDER` - 1] (0 mask-only); sizes within the capacities. A sample rate whose norm alpha is not strictly between
  0 and 1 is refused with `DFN2_GRID_ERR_SAMPLE_RATE`, so what `dfn2_grid_make()` accepts `dfn2_grid_validate()` accepts. Status codes
  `DFN2_GRID_ERR_{NULL,SAMPLE_RATE,N_FFT,N_ERB,DF_BINS,MASK_LOOKAHEAD,DF_LOOKAHEAD,CAPACITY,INCONSISTENT}`.
- Capacities (compile time, one `-D` on every unit raises them): `DFN2_MAX_N_FFT` 1024, `DFN2_MAX_N_ERB` 32, `DFN2_MAX_DF_BINS` 96,
  `DFN2_MAX_DF_RING` 5 (mask-only 2). A grid above one is refused with `DFN2_GRID_ERR_CAPACITY`; a pair with ring > 5 (2/4 -> 7)
  needs `-DDFN2_MAX_DF_RING=7` (`tests/dfn_pairs.py` `defines()` adds it). Still compile time: `DFN2_DF_ORDER` 5, `DFN2_MASK_ONLY`,
  `DFN2_FRAMES_PER_CALL`, the graph geometry, `DFN2_FEATURE_VERSION`, the normaliser starting points. Ring 5 holds every pair with
  mask + df <= 4; 1/4 and 2/3 need 6, 2/4 needs 7.
- API: `dfn2_framing_config(cfg, grid, fft, window)` (zeroes `cfg` on an invalid grid, so `ac_stft_get_mem_size()` /
  `ac_istft_get_mem_size()` of it are 0); `int dfn2_state_init(st, grid, stft, istft)` (-1 on an invalid grid);
  `dfn2_apply_atten_lim(n_bins, ...)`; `int dfn2_model_io_init(state, grid)`; `dfn2_model_io_descriptor_default/_validate(grid, d)`;
  `dfn2_prepost_config_defaults(cfg, mode, grid)` and `DFN2PrepostConfig.grid`; `dfn2_prepost_grid(p)`. `DFN2_MODEL_READY_FRAMES`,
  `DFN2_PREPOST_LATENCY_FRAMES` and the `DFN2_PREPOST_*_ELEMENTS` size macros become `dfn2_model_io_ready_frames(state)`,
  `dfn2_prepost_latency_frames(grid)` and the inline `dfn2_prepost_{erb_window,spec_window,erb_mask,convp_window,coefs}_elements(grid)`.
  `DFN2_REQUIRE_LOOKAHEAD_PAIR_LINK()` and the pair symbol (`dfn2_lookahead_mask<M>_df<D>`, "DFN2 / DFN3 lookahead pairs" below) are
  gone: a pair mismatch is refused at run time by the descriptor, the pool hash and the grid check. `DFN2_DF_ORDER` stays fixed at 5:
  defining it on the build line is a `#error` in `dfn2_grid.h`.
- Accelerator boundary: `DFN2ModelIOState.erb_window`, `.spec_window` and `.df_convp_window` are flat capacity-sized arrays used
  packed at the grid's stride (`erb_window[f * n_erb + b]`, ...), the push helpers take `(float *window, const float *frame, n_erb |
  df_bins)`, `dfn2_model_io_validate_arrays(gru, convp, df_bins)`, `dfn2_model_io_push_features(state, erb, spec)`, and the
  `DFN2PrepostInputs/Outputs` tensor pointers are flat `const float *` / `float *` with unchanged `*_elements` counts. `DFN2State`
  holds a `DFN2Grid grid` first and capacity-sized arrays; `df_ring_re/im` and `hi_delay_re/im` are one full-band pair
  `masked_re/masked_im[ring][DFN2_MAX_N_BINS]`.
- Link symbol: `DFN2_REQUIRE_VARIANT_LINK()` references `dfn2_variant_{full|mask_only}_n<MAX_N_FFT>_e<MAX_N_ERB>_d<MAX_DF_BINS>_r<MAX_DF_RING>`
  (for example `dfn2_variant_full_n1024_e32_d96_r5`): objects built with a different variant or capacities do not link; the grid and the
  pair are not in it. `dfn2_frames_per_call<N>` is unchanged.
- Pool identity: `DFN2_PREPOST_CARVE_VERSION` goes 8 -> 9 (the state grew by `sizeof(DFN2Grid)` and holds capacity-sized arrays), and
  the pool hash now folds the whole grid for every grid (lookahead pair, both alphas, normaliser starts), so pool sizes and hashes
  changed and a `DFN2PrepostMemReq` recorded by an earlier build (carve 8) is refused by `_init_ex`. The normaliser starting points the
  hash reads are `dfn2_norm_starts[]`, exported by `dfn2_process.c` (the unit that initialises the state); units built with other
  starting points still link, and the hash is `dfn2_process.c`'s. Capacities are not in the hash; they change `bytes` and the link symbol. Measured on a 64-bit host with the default capacities: `sizeof(DFN2State)`
  67,424 B (mask-only 15,360), `sizeof(DFN2ModelIOState)` 130,712 B (5,784), `sizeof(DFN2Grid)` 56; `DFN2_IO_FREQ` / `DFN2_IO_TIME` pools
  210,336 / 213,984 B at 16 kHz (pair 0/0), 213,456 / 220,688 B at 32 kHz (0/0), 219,648 / 234,048 B at 48 kHz (1/1); mask-only
  25,632 / 29,280, 28,752 / 35,984 and 34,944 / 49,344 B (48 kHz 1/0). A smaller grid does not shrink the state: `-DDFN2_MAX_N_FFT=256
  -DDFN2_MAX_N_ERB=24` brings the 16 kHz pool to 174,784 / 178,432 B.
- The 48 kHz 1/1 chain is unchanged. Outputs of the run-time library were compared with the former build-time library through a
  stand-in accelerator (whole-chain digests, `DFN2_IO_FREQ` and `DFN2_IO_TIME`, tiny / huge / non-finite heads and state, skipped and
  unwritten frames) for 15 grid, lookahead pair and mask-only combinations (16, 32 and 48 kHz; full pairs 0/0, 0/1, 1/1, 1/3, 2/0, 2/4, mask-only masks 0..2) in
  NEON and scalar builds: all identical. The comparison used a scratch harness that is not in the repo.
- Board samples (outside this repo) own the (sample rate, FFT size) -> n_erb, df_bins, mask / df lookahead table (16000/256 -> 24, 96,
  0/0; 32000/512 -> 28, 96, 0/0, provisional, no model trained; 48000/1024 -> 32, 96, 1/1), build the grid with `dfn2_grid_make()` and
  pass it down (`alg_ai3_aec_dfn.c` and the pipeline example mains leave out the 32000/512 row: their AEC has no 32 kHz grid). `alg_ai3_dfn.c` and `alg_ai3_dfn_lite.c` (mask-only, library units built with `-DDFN2_MASK_ONLY`, object directories
  apart, `df_lookahead` 0 in every row) take `--sample-rate` and `--fft-size` (default 48000 and 1024) and refuse a misspelt token that
  begins `--sample` or `--fft` (usage, exit 2). `alg_ai3_aec_dfn.c` takes `--ai-sample-rate` and `--ai-fft-size` for the model grid and
  keeps `--sr` as the host rate: the stage directly when the rates are equal, otherwise the rate bridge, which needs the 48 kHz / 1024
  model and refuses anything else with a message. `uvc_ai_nr_stream.c` and `uvc_audio_live2a.c` stay 48 kHz only with no flags and build
  the grid from their own one-row constants. Every DFN2 sample reads the ERB matrices from `/mnt/sd/dfn2_blobs/fb_<sr>_<n_erb>.bin`, the
  exporter's `erb_matrix.bin` (`int32 n_bins`, `int32 n_bands`, `float32 erb_fb[]`, `float32 erb_inv[]`, both bin-major) renamed for
  its grid; this replaces the single `erb_matrix.bin` name the two UVC samples and `alg_ai3_aec_dfn.c` used. Not run on a board from here.
- `DeepFilterNet2/train.py` `validate_signal_config` now asks for `n_erb % 4` instead of `% 8` (shared by the trainer and `inference.py`).
  The encoder's two stride-2 stages need only `% 4`: 20, 24, 28, 32 and 36 bands build and run, 30 does not; upstream DeepFilterNet's
  stricter `% 8` is no longer kept, so a grid with 28 bands (32 kHz) can be trained. `UPSTREAM_ALIGNMENT.md` and the
  contract test follow (`test_n_erb_divisibility_is_the_architectures_own_rule` builds and runs the accepted widths).
- Tests: `tests/test_dfn2_grid.py` (every refusal and status code, the derived fields, `make` agreeing with `validate` over a sweep of
  sample rates, the `n_erb` overflow cases under UBSan, `dfn2_framing_config` on a refused grid, the `DFN2_DF_ORDER` `#error` in C11 and
  gnu99, `dfn2_norm_alpha` against `train.py` bit for bit, C against Python from one binary on every grid) and
  `tests/test_dfn2_runtime_grid.py` (capacity independence, pool identity, the normaliser starting points of `dfn2_process.c` (this
  replaces the former "mixed objects must not link" gate), no grid in the library, the variant link symbol, the standalone test header);
  `tests/test_dfn2_lookahead_pairs.py` builds the C suites for the shipped pair and 2/4 on the 48, 32 and 16 kHz grids. The other DFN2
  tests build their grid through `tests/dfn2_test_grid.h`, which also holds the one `dfn2_test_band_borders()`; `tests/dfn_pairs.py`
  holds the shared `dfn2_grid_config()` and `dfn2_write_stream_input()`. Documentation: the DFN2 and AINR READMEs ("Choosing the
  grid", "Calling the library", "DFN2 grid") and the HTML pages `ainr_dfn2_grids.html` and `ainr_dfn2_usage.html`.

### DFN2 stage 1 alone: `--mask-only` / `-DDFN2_MASK_ONLY`

- `inference.py --mask-only` (alias `--mask_only`): also writes the stage-1-only result (ERB mask, no deep filter, same
  checkpoint) beside each output as `<name>_mask_only.wav`; the normal output is still the full model. `model.py` gains
  `apply_erb_mask()` (the stage-1 mask expansion `compose()` already used) and `compose_mask_only()` (= `compose()` with
  alpha 0, checked bitwise).
- `export_onnx.py --mask-only` and `inference.py calib --mask-only` write the stage-1 graph: inputs `erb`, `spec`, `h_gru`
  (three rows: encoder + ERB decoder, no deep-filter decoder), outputs `erb_mask`, `h_gru_out`; no `df_convp_history`. It has
  its own `state_layout_version` 9 (the full graph stays 8), `variant: mask_only` and `df_lookahead` 0 in the metadata. Five
  GRU nodes become three; with `--frames-per-call N` the `df_conv0` split for the pathway tail is not needed. The mask head
  is the full model's (same numbers). The encoder's spec-side convolutions and `df_fc_emb` stay (they feed the embedding), so
  the saving is the deep-filter decoder only; no latency or size figure has been measured.
- C: `-DDFN2_MASK_ONLY` on every translation unit builds the same model: layout 9 (`DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY`;
  the full one is `_FULL`, 8), `DFN2_MODEL_GRU_ROWS` 3, no deep-filter rings, coefficient/alpha heads or pathway window (the
  `DFN2PrepostInputs/Outputs` fields and the `dfn2_model_io_validate_arrays` pathway argument do not exist), the grid's
  `df_lookahead` must be 0 (`dfn2_grid_make()` returns `DFN2_GRID_ERR_DF_LOOKAHEAD` otherwise) and `df_bins` may reach `n_bins`, so the
  latency is the grid's `mask_lookahead` frames. The ring capacity of a mask-only build is 2 (mask lookahead 2 needs
  `-DDFN2_MAX_DF_RING=3`). `dfn2_compose*()` keep their signatures and
  ignore `coefs`/`alpha`; the final attenuation-limit mix (`--atten-lim` in Python, `atten_lim_db` /
  `dfn2_prepost_set_atten_lim` in C) is kept and applies to the stage-1 output. Without the define nothing changes (`make test` digests identical before and after the stage-1 change itself).
  Not covered: the pipelines' DFN unit tests (their stand-in accelerator writes coefficient heads) and the Python pipeline mirror
  build the full model only.

### Prepost borrows the application's AcIstft

- The DFN2/DFN3 prepost classes (TIME path) take a borrowed `AcIstft` built from `dfn2_framing_config()` /
  `dfn3_framing_config()`; inverse FFT and overlap-add stay with the application, the FREQ path is unchanged. The TIME pools
  shrink by the `AcIstft`, so `DFN2_PREPOST_CARVE_VERSION` and `DFN3_PREPOST_CARVE_VERSION` go 7 -> 8 (outputs bit-identical); the DFN2
  one goes on to 9 with the run-time grid above.

### DFN2 multi-frame export: N frames per invocation

- `DeepFilterNet2/export_onnx.py --frames-per-call N` (default 1) and `inference.py calib --frames-per-call N`: the graph
  takes `N + 2` feature frames and returns the heads of N consecutive frames; the three GRUs run over the N frames as one
  sequence (5 GRU nodes, as before), `h_gru_out` is the state after the last frame, and `df_convp_history_out` is the last
  five frames of the pathway input (for N > 5 the last five frames of the DF input convolution are computed from their own
  slice of the `spec` window, because the in-place rule forbids a state output produced by a Slice). N = 1 writes the same
  ONNX and JSON bytes as before (compared under a fixed `PYTHONHASHSEED`, 0..3; the exporter's optimizer pass order comes
  from a set, so the bytes differ between runs with a random seed, as they did before this change).
  Both command lines, and `StatelessDFN2Heads`, refuse an N outside 1..64 (`MAX_FRAMES_PER_CALL`, the C host's limit).
- Export metadata of an N > 1 graph: `frames_per_call`, `chunk_window_alignment`; `input_feature_frames` = N + 2 and
  `output_frames_per_invocation` = N. `onnx_streaming_contract.validate_frames_per_call` refuses a graph whose metadata
  disagrees with its shapes and a one-frame graph that records `frames_per_call`.
- C: `DFN2_FRAMES_PER_CALL` (1..64, `#error` outside; AINR Makefile variable of the same name, the `-D` flag is added only
  when N != 1). Window of N + 2 frames, first call ready after `M + N` pushed frames and then every N,
  `dfn2_model_io_frame_slot()`, `DFN2ModelIoDescriptor.input_frames` = N + 2 (the struct stays 18 fields / 72 bytes),
  commit composes the N frames in one burst, `post_process` still returns one hop per call, latency
  `1 + M + D + N - 1` hops (`dfn2_prepost_latency_frames(grid)` + 1). N > 1 is folded into the pool hash and objects built for
  different N do not link (`dfn2_frames_per_call<N>`). A unit written for one frame per call does not compile for N > 1
  unless it defines `DFN2_MULTI_FRAME_HOST`; the pipelines DFN stage stays at N = 1.
- DFN2 C descriptor ABI: `DFN2ModelIoDescriptor` is the 18-field, 72-byte struct of 778dfed; there is no `frames_per_call`
  field and N is `input_frames - 2` (`dfn2_model_io_descriptor_default()` writes `DFN2_FRAMES_PER_CALL + 2`, `_validate()`
  accepts only that). With a 76-byte struct, an adapter compiled against the previous header and linked with the new library
  had 4 bytes written past its descriptor by `_default()` and read past it by `_validate()`. Now such an adapter
  (`input_frames` = 3) works with an N = 1 library and is refused by an N > 1 one. In C11 builds `_Static_assert` pins the
  size (72 bytes) and the field list (18). `DFN2_MODEL_IO_LAYOUT_VERSION` 8 and every N = 1
  output are unchanged by the option. Test: `tests/test_dfn2_frames_per_call_c.py::test_a_descriptor_of_the_one_frame_header_is_safe_for_any_frame_count`.
- `DFN2_MODEL_IO_LAYOUT_VERSION` stays 8 and the option does not move `DFN2_PREPOST_CARVE_VERSION`: the state tensors do not
  change, and with N = 1 the pool size, hash and compile lines are those of a build without the option (rationale in
  `DeepFilterNet2/README.md`, "Multi-frame export").
- Tests `tests/test_dfn2_frames_per_call.py` and `tests/test_dfn2_frames_per_call_c.py`, added to `make test-pairs`.
- Not measured: a target toolchain, GRU support for a sequence longer than one, quantized accuracy of an N-frame graph (all
  equivalence checks use random-initialised models and a stand-in accelerator).

### Calibration: the NPZ report no longer overwrites the graph sidecar

- A calibration run exports `<stem>.onnx` and the exporter writes that graph's metadata to `<stem>.json`; in NPZ mode the
  calibration report went to the same `<stem>.json` and replaced it (the graph's `input_schema` was lost). The NPZ report is
  now `<stem>.calib.json` (`calibration_io.calibration_report_path()`). The BIN `manifest.json` and the ONNX `<onnx>.json`
  keep their names. `PTQ/calib_analyze.py` reads `<stem>.calib.json` first and falls back to `<stem>.json` only when that
  file says `artifact_format` is `numpy_npz`, so archives written before still load.

### DFN2 / DFN3 lookahead pairs: 15 legal pairs, exported and run

- Legal pairs are `mask_lookahead` in 0..2 and `df_lookahead` in
  0..`df_order`-1, independent of each other (15 pairs); the former rule
  `df_lookahead <= mask_lookahead` is gone from the models, the C range checks
  and the tests. A checkpoint trained for one pair is still refused under
  another, with one shared instruction (`onnx_streaming_contract`).
- The graph, tensor names, shapes, state layouts (DFN2 8, DFN3 9) and the shipped
  1/1 graph are unchanged; `mask_lookahead` only selects the host window
  `[t-(2-M) .. t+M]`. `feature_windows()` takes the lookahead (no default) and
  validates it when called; the export metadata gains `mask_lookahead`,
  `df_lookahead` and a derived `input_window_alignment` (unchanged string for 1);
  the calibration reports (`inference.py calib`, `inference_batch.py calib`) name
  the pair.
- C: `DFN3_MASK_LOOKAHEAD` / `DFN3_DF_LOOKAHEAD` are build
  constants (defaults 1/1) range-checked by preprocessor `#error` in every
  language mode; objects built for different pairs fail to link (a one-byte
  symbol named after the pair, no code or allocation); model-io readiness is
  `MASK + 1` frames. DFN2's pair is two fields of the `DFN2Grid` (see "DFN2 grid is a
  run-time value" above, which supersedes this for DFN2: no build constants, no pair
  symbol, `dfn2_model_io_ready_frames()`, range checks in `dfn2_grid_make()`). DFN2 (cascade) delays
  `M + D` frames with a ring of `max(DF_ORDER, M + D + 1)` (`grid.ring`); DFN3 (parallel) delays `max(M, D)` frames with a
  ring of `DF_ORDER + max(M, D) - D`, and keeps the heads in the ring when
  `D > M` (`DFN3_HEAD_QUEUE`). For the shipped pair the code, state sizes, pool
  hash and test digests are unchanged. `dfn3_compose()` documents its
  same-frame head pairing.
- Tests: `tests/dfn_pairs.py` is the one source of the pair set (probed from the
  model constructors), the shipped pair (`config.ini`) and the compile flags
  (`make print-cflags`, `make print-sources`); `make test-pairs` runs the
  per-pair pytest files. New: `test_dfn_lookahead_link.py` (link and compile
  guards), `test_dfn_lookahead_calibration.py`, `test_dfn_lookahead_contract.py`,
  `test_dfn2_lookahead_pairs.py`; the DFN3 stream driver gained a pool-identity
  check across pairs. C builds run for the six pairs with `D <= M` plus (0,1),
  (1,3), (2,4).

### Source comments condensed

- Comments and docstrings in the AINR/AIAEC model C/H files (dfn2, dfn3, gtcrn,
  RNNoise-ERB `process.*`, ulcnet, deepvqe, aiaec) and their Python model and
  streaming modules were reduced to contract text (C/H comment lines 2,998 ->
  1,700; Python 1,283 -> 963). Code, identifiers, literals and generated object
  code are unchanged. The records below were removed from the sources.
- DFN2/DFN3 `model.py` upstream alignment: `df_dec.df_gru` takes the module
  default `linear_groups=8` (checkpoint weight `(8, 64, 32)`; 16 breaks loading);
  the `lsnr` head is omitted (513 parameters, loss term not trained), so a
  streaming port cannot skip the ERB/DF stages on clean frames; DFN3's 257-parameter
  `df_fc_a` is kept for the 2,135,484 reconciliation; the released DFN3
  `convt_depthwise` key is never read upstream; the DF decoder guard
  (`emb_in_dim == df_hidden`) intentionally differs from upstream's.
- DFN2/DFN3 `process.h`: the grid is 1024/512 (DF cutoff 4500 Hz instead of
  4800 Hz at 960/480); `ERB_NORM_ALPHA` is rounded to 3 decimals (effective tau
  0.9644 s); `ERB_NORM_SCALE_DB = |log floor - init_lo|`; `ANALYSIS_SCALE`
  is the libDF `wnorm` residual 1/32 and acts only on the feature branch;
  `SPEC_NORM_EPS` stays in C although the trainer dropped it (denormal flush);
  `torch.istft` rejects `center=False` at 1024/512, and the causal EMA carries a
  first-frame difference through a whole 3 s segment (3 tau = 273 of 281 frames).
- Latency figures: DFN2 identity path 3 hops (1536 samples, 32 ms at 48 kHz);
  DFN3 2 hops (1024 samples, 21.33 ms).
- RNNoise-ERB normaliser init values come from this project's 16 kHz corpus
  (libDF's -60/-90 dB would start the EMA 35..48 dB off for the triangular bank;
  0.001 against the measured 0.008161 would put the top bin 2.86x out).
- ULCNet/DeepVQE-S `prepost`: analysis is the rolling `center=False` schedule;
  centered frame k and rolling frame k-1 cover the same samples and window (bit
  identical when measured), and algorithmic latency stays one hop (synthesis
  half-window trim). Each `prepost.c` is a separate translation unit so that the
  process and model-io files stay independently linkable.
- DeepVQE-S `frame_skip()` fails closed (silence): its stream 0 is the raw
  microphone, so pass-through would emit the full echo; the cost is a one-frame
  notch. The ULCNet adapter cannot verify that the descriptor `delay_depth`
  equals the exported depth; there is no exporter-generated descriptor header yet.
- ULCNet model-io layout versions 3-17 and DeepVQE-S 1-3 are retired; numbers
  are never reused.

### Removed (2026-10-23)

- Dead C code with no caller in any supported configuration: `dfn2_post_filter`
  and `dfn3_post_filter` (with their `df_common_post_filter` helpers, the
  `DFN*_MASK_PF` / `DFN*_PF_BETA` macros and the guarded call sites; the macro
  was hard-defined to 0, so the post-filter was never compiled), the empty
  `rnnoise_tables_init`, and the unused `dfn3_model_io_init`. The Python
  `mask_pf` option and the shipped output are unchanged.

### Changed (2026-10-22)

- DFN2/DFN3 memory descriptor hashes distinguish the 32-bit target ABI while
  preserving 64-bit hashes and layouts. Pool-walk locals initialize explicitly
  for GCC ARM32; strict C11 test declarations and array qualifiers are portable.
- ARM32 model code selects scalar twins automatically; shared FFT dispatch is
  independent. Model geometry, state, presets and latency are unchanged.

### Added

- Restored the independent DeepFilterNet3 band-split comparison branch from
  commit `c0ddbf84aac9d7dbd66d5627690a6c03a68a293a`, adapted to current shared
  training, calibration, ONNX and audiolib C interfaces. DFN2 remains available.

### Changed (2026-10-21)

- RNNoise-ERB 的 C 前後處理改用呼叫端持有的共用 FFT／STFT／ISTFT；完整
  512-sample frame、512/512/256 格點、縮放與 gain 乘法順序、首 hop 和
  overlap-add 行為維持不變。前後處理 layout 為 2，GRU／ONNX state layout 仍為 1。
- 新增 framing 尺寸、窗、縮放與模式的拒絕檢查、獨立建立的測試物件、頻譜修改／
  延遲／重置對照，以及測試 header 依賴。文件明確說明模型窗逐位元要求與 NULL 行為。
- 本機獨立 static memory 由 15,328 增至 31,136 bytes；固定 frame 的前後處理
  （不含網路推論）在 SIMD=0／1 下分別加速約 2.12／3.02 倍。FFT 捨入差異已對照
  舊實作與 Python 量測；相同頻譜的特徵處理保持逐位元相同。尚無本地已訓練權重，
  感知品質未量測，固定係數網路測試僅作數值整合驗證。

### Restoration validation (2026-10-20)

- Integrated Python suite: **220 passed**, running
  `python -m pytest AINR/DeepFilterNet2/tests AINR/DeepFilterNet3/tests AINR/tests -q`
  from the repository root.
- `make -C AINR WERROR=1 lib test-simd` and
  `make -C AINR SIMD=0 WERROR=1 test` passed. The DFN2/GTCRN output
  digests of that date were unchanged; DFN3 scalar/NEON stream digest was `5b831894`. The frozen-digest
  checks were removed on 2026-10-23: the current tests check reproducibility and NEON/scalar agreement only.
- A tiny synthetic 48 kHz corpus exercised train, resume, checkpoint load,
  WAV inference, normalizer calibration, graph/calibration export and ERB
  export. Batch-1 / batch-3 ONNXRuntime replay errors were at most
  `2.98e-7` / `2.38e-7` absolute in that smoke run.
- All 17 pre-existing DFN2 source/header/config/documentation files retained
  their recorded SHA256 values. The restored DFN3 has independent names and
  C symbols; the build includes both models.

These checks validate integration and arithmetic, not trained audio quality.
Use accepted production checkpoints or train both models before measuring
noise suppression or speech preservation.
