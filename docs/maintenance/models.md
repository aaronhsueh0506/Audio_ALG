# 模型驗收

## 11. AINR framework gate

Public AINR models are RNNoise-ERB, GTCRN, DeepFilterNet2, and DeepFilterNet3. Full training
and trained-model quality are out of scope.

### 11.1 Dataset generator

Run small real end-to-end jobs separately at 16 kHz and 48 kHz:

- [ ] generate;
- [ ] interrupted-run resume;
- [ ] refusal of a plain re-run into a non-empty output;
- [ ] index-gap rejection and temporary-WAV cleanup;
- [ ] pack;
- [ ] mmap load;
- [ ] WAV-only layout (`NNNNNN.wav`, leftover JSON ignored);
- [ ] post-resample `effective_rms_dbfs` validation;
- [ ] train/validation clipping contract;
- [ ] rejection of mixed sample-rate directories;
- [ ] packed sample-index validation.

The generator intentionally does not persist config, seed, or per-sample JSON.
Resume therefore cannot detect a changed generation distribution; that is a
documented WAV-only trade-off, not a contract-mismatch gate. Use a fresh output
directory when config or sample rate changes.

Run:

```bash
cd Audio_ALG
python3 -m pytest -q AINR/dataset_gen/tests AINR/tests
```

### 11.2 Training-framework smoke

For every public model, use a tiny packed dataset and run at least 10--20
optimizer steps. Validate:

- [ ] CPU smoke;
- [ ] `--packed-dir`;
- [ ] `--gpu` argument and device selection;
- [ ] `--mmap`;
- [ ] progress reporting;
- [ ] checkpoint save/resume;
- [ ] dataset/grid/model-contract mismatch rejection;
- [ ] EMA and scheduler resume;
- [ ] NaN/Inf halt;
- [ ] validation does not update model state;
- [ ] deterministic seed and split behavior.

A short CUDA smoke may be executed on the training machine. A long training
run is not required.

### 11.3 Reference inference

A legal checkpoint created from a randomly initialized model is sufficient.
For each model verify:

- [ ] checkpoint load;
- [ ] WAV input/output;
- [ ] finite output;
- [ ] sample-rate/grid mismatch rejection;
- [ ] streaming state and reset;
- [ ] lookahead/warm-up frame indexing;
- [ ] every advertised export path;
- [ ] Python/C feature parity;
- [ ] C pre/post SIMD/scalar parity;
- [ ] accelerator-boundary tensor shape, layout, normalization, and latency
      documentation.

Do not claim trained-model quality without a trained checkpoint.

### 11.4 C pre/post archive

`AINR/Makefile` builds `libainr_prepost.a` — `dfn2_grid`, `dfn2_process`, `dfn2_model_io`,
`dfn2_prepost`, `dfn3_process`, `dfn3_model_io`, `dfn3_prepost`, `gtcrn_process` and
RNNoise-ERB's `process.c` (member `rnnoise_process.o`; RNNoise-ERB's own Makefile builds its
tests). The members call audiolib, so a link of the archive takes audiolib's archive too.

```bash
make -C AINR SIMD=1 WERROR=1 lib
make -C AINR SIMD=1 WERROR=1 print-lib-path   # absolute path of THIS config
make -C AINR SIMD=0 WERROR=1 test
make -C AINR test-pairs   # DeepFilterNet2/3 lookahead pairs other than the shipped 1/1
make -C AINR/RNNoise-ERB test   # ERB table, feature contract, features, framing contract, SIMD/scalar
```

- [ ] Objects, test binaries and the archive are configuration-keyed
      (`build/simd<N>-<sig>/`), so a `SIMD=0` build never hands back the
      `SIMD=1` archive; resolve the archive with `print-lib-path`, never by
      spelling the directory.
- [ ] DeepFilterNet2 and DeepFilterNet3 lookahead pairs (`mask_lookahead` 0..2,
      `df_lookahead` 0..4, 15 pairs, shipped 1/1; the pair is a field of the
      run-time spec): the Python parts pass for all pairs,
      `tests/test_dfn3_prepost_c.py` runs all 15 against one library build, and
      `make -C AINR test-pairs` rebuilds the DFN2 C hosts and the DFN3 stream host
      only for the pairs the tests list (the six pairs with `D <= M`, and (0,1),
      (1,3), (2,4)); a pair outside that list is not claimed as tested in those
      hosts, and the audio quality of any pair other than 1/1 is unmeasured (no
      checkpoint).
- [ ] The recurrent state of the AINR classes (DeepFilterNet2, DeepFilterNet3, GTCRN, RNNoise-ERB) belongs to the application:
      registration is all-or-none (a pointer with a count of 0, or a count with a NULL pointer, is refused), the state
      generation is 1 after init and advances on a reset and on a refused `validate_run`, finish or validation (the first `mask_lookahead` hops of DeepFilterNet2 and DeepFilterNet3 run no accelerator job and move nothing), and a
      refusal zeroes any registered state (`tests/test_c_prepost.c` for DeepFilterNet2 and GTCRN, `tests/test_dfn3_stream.c` for DeepFilterNet3,
      `RNNoise-ERB/test/test_rnnoise_features.c` for RNNoise-ERB, and `tests/test_dfn2_prepost_c.py::
      test_state_generation_counts_every_zeroing_and_nothing_else`) pass.
- [ ] The DeepFilterNet2 grid is a run-time value (`DFN2GridSpec` -> `dfn2_grid_make()`; the library holds no grid, preset or
      default, and the application owns the (sample rate, FFT size) table): `tests/test_dfn2_grid.py` (every refusal in check
      order, `make` agreeing with `validate`, the `n_erb` overflow cases under UBSan, `dfn2_norm_alpha()` equal to
      `make_norm_alpha` of `train.py`) and `tests/test_dfn2_runtime_grid.py` (the whole chain on every grid and pair, pool bytes
      and hash equal to an independent Python layout mirror for both models, a foreign pool refused) and `tests/test_dfn_lookahead_link.py`
      (one build links and runs the full and the mask-only model) pass;
      `tests/test_dfn2_lookahead_pairs.py` builds the C suites on the 48, 32 and 16 kHz test grids for the shipped pair and 2/4;
      a stream pool descriptor recorded under another carve version (`DFN2_PREPOST_CARVE_VERSION` = 15) is refused. DeepFilterNet3
      is the same (`DFN3GridSpec` -> `dfn3_grid_make()`; its pair refusals are in `tests/test_dfn3_stream_c.py`).
- [ ] DeepFilterNet2 frames per call (`export_onnx.py --frames-per-call N`, N in 1..64; the C side takes it as
      `DFN2GridSpec.frames_per_call`): N = 1 is the one-frame graph byte for byte; for N > 1 the chunked stream equals
      the one-frame stream (`tests/test_dfn2_frames_per_call.py`, and `tests/test_dfn2_frames_per_call_c.py` for the C host,
      both in `make -C AINR test-pairs`); `make test` and the pipelines stay at N = 1 (the pipeline hop and rate bridge
      refuse any other value). The accelerator toolchain's support for a GRU with a sequence longer than one and the
      quantized accuracy of an N-frame graph are not measured.
- [ ] No model library (AINR, AIAEC) holds framing, FFT or window code and no Makefile passes a dead `-D` flag:
      `make -C pipelines audit-no-transform` and `make -C pipelines audit-dead-defines` pass.
- [ ] `WERROR=1` actually reaches the compiler.
- [ ] The SIMD knob changes every member that includes `utility/simd_kernel_nn.h`
      (dfn2/dfn3 `process`, `model_io`, `prepost`, `gtcrn_process` and `rnnoise_process`:
      all eight members); never mix a `SIMD=0` archive with a `SIMD=1`
      application, and resolve the archive with `print-lib-path`.

## 12. AIAEC framework gate

The current public candidates are Align-CRUSE, Align-ULCNet, DeepVQE-S, and
CAGCRN. A candidate that is not intended to
be runnable must be clearly marked experimental or removed from the public
surface.

### 12.1 Dataset generator

Run:

```bash
cd Audio_ALG
python3 -m pytest -q AIAEC/dataset_gen/tests
```

Pass conditions:

- [ ] Five-stem contract passes.
- [ ] `linear_error` is not output-limiter processed.
- [ ] Complete stateful PBFDKF scenarios are rendered before chunking.
- [ ] Behavior hash is stable across supported Python versions.
- [ ] Source hash and behavior hash retain their separate meanings.
- [ ] Final WAV writes are atomic; leftover JSON is neither required nor read.
- [ ] Plain re-run, index gaps, and conflicting resume start indices fail
      closed.
- [ ] Temporary-WAV cleanup, pack, and mmap load pass.
- [ ] Every public model view maps stems consistently.
- [ ] 16/48 kHz model-grid validation passes.
- [ ] Packed four-stem version and PBFDKF behavior-hash compatibility are
      rejected without silent migration.

### 12.2 Training-architecture smoke

Run:

```bash
cd Audio_ALG
python3 -m pytest -q AIAEC/tests
```

For every public candidate, run a tiny packed dataset for 10--20 optimizer
steps and verify:

- [ ] `train.py --packed-dir ... --gpu ... --mmap`;
- [ ] finite loss;
- [ ] checkpoint save/resume;
- [ ] dataset fingerprint and split indices are stored;
- [ ] PBFDKF behavior contract is stored;
- [ ] contract mismatch fails closed;
- [ ] EMA, scheduler, and non-finite halt behavior;
- [ ] validation does not update training state.

### 12.3 Reference inference

For every public candidate verify:

- [ ] `inference.py` loads a legal random checkpoint.
- [ ] Mic/far or linear-error/far input mapping is correct.
- [ ] Feature and waveform shapes are correct.
- [ ] Supported 16/48 kHz grids match the model README.
- [ ] Offline/streaming behavior, state, reset, cache, and lookahead are
      explicit.
- [ ] Hardware inference tensor layout, normalization, output meaning, and
      pre/post-processing are documented.

No production quality claim is required or permitted without trained models.

### 12.4 C pre/post archive

`AIAEC/Makefile` builds `libaiaec_prepost.a` — `ulcnet_model_io`,
`ulcnet_prepost`, `deepvqe_process`, `deepvqe_prepost`.

```bash
make -C AIAEC SIMD=1 WERROR=1 lib
make -C AIAEC SIMD=1 WERROR=1 print-lib-path   # absolute path of THIS config
make -C AIAEC SIMD=0 WERROR=1 test             # lib + pytest
```

- [ ] The archive is configuration-keyed (`build/simd<N>-<sig>/`, keyed on
      `CC`/`AR`/`CFLAGS`/`CPPFLAGS`/`SIMD`/`WERROR`) and a signature collision
      is refused rather than reinterpreted; resolve it with `print-lib-path`.
- [ ] The SIMD knob changes every member that includes `utility/simd_kernel_nn.h`
      (`ulcnet_process`, `deepvqe_process`, `deepvqe_prepost`); never mix a `SIMD=0` archive with a `SIMD=1`
      application, and resolve the archive with `print-lib-path`.
- [ ] Each pre/post class (`ulcnet_prepost`, `deepvqe_prepost`) holds per-frame
      functions and the model state (`pre_frame`, `views`, `validate_run`, `post_frame`, `zero_state`); the
      per-call lifecycle is the model stream's (`ulcnet_stream`, `deepvqe_stream`). It is a translation
      unit of its own that uses `ulcnet_process` / `deepvqe_process`, which stay
      independently linkable for their own parity tests, and its byte-identity
      tests against the hand-composed path pass.
- [ ] The grid is a run-time value (`UlcnetGridSpec` -> `ulcnet_grid_make()`,
      `DeepVqeGridSpec` -> `deepvqe_grid_make()`): both classes run 16000/512 and
      48000/1024 from one build (`test_class_matches_the_hand_composed_path` with `grid=16000,512` and `grid=48000,1024`),
      a pool descriptor recorded for another grid or delay depth is refused by the stream's `init`
      (`test_pool_follows_the_grid_not_d` for the class pool; the stream gates are in `stream/aiaec/*/tests/lifecycle.c`), and a refused
      `validate_run` advances the state generation and zeroes any registered state
      (DeepVQE-S: `test_state_generation_counts_restarts`; Align-ULCNet: `test_reset_clears_state` and
      `test_per_frame_functions_refuse_misuse_and_report_each_failure`; 1 after init for both classes).

## 13. Customer header set

The product path of DFN2, DeepVQE-S and Align-ULCNet (`ainr.h` / `aiaec.h`) uses these project headers:

| Header | For |
|---|---|
| `stream/ainr/ainr.h` | DFN2 product (PCM, PCM -> spectrum, spectrum -> spectrum); `cfg.model_id` picks the model (`AINR_MODEL_ID_FULL` 1, `AINR_MODEL_ID_LITE` 2, `AINR_MODEL_ID_FULL_L0` 3; 0 / unknown are `AINR_ERR_MODEL_ID`); `ainr_get_graph_info()` reports the graph (ports, the ERB table size `n_bins` / `n_erb`, `queue_frames`; no file name); every entry refuses an N without a graph row with `AINR_ERR_NO_GRAPH`; also the sample-side loader `ainr_erb_file_load()` of the ERB matrix file, which the sample names `fb_<cfg.sr>_<gi.n_erb>.bin` (checks the header `n_bins` / `n_erb`; header-only, the library reads no file) |
| `stream/ainr/bridge/ainr_bridge.h` | DFN2 on an 8 / 16 kHz host (the 48 kHz model behind a rate bridge) |
| `stream/aiaec/aiaec.h` | DeepVQE-S and Align-ULCNet product, one archive; `cfg.model_id` picks the model (`AIAEC_MODEL_ID_E2E` 1 = DeepVQE-S, `AIAEC_MODEL_ID_HYBRID` 10 = Align-ULCNet; 0 / unknown are `AIAEC_ERR_MODEL_ID`; the header carries no model name); `aiaec_get_graph_info()` reports the graph (ports and input kind; no file name); every entry refuses an N without a graph row with `AIAEC_ERR_NO_GRAPH`; also declares the hybrid model's linear AEC front end `aiaec_front_*` (implemented in `libaiaec_front.a`, which links the AEC library; an end-to-end caller links neither; the end-to-end model is `AIAEC_ERR_INPUT_KIND`, 0 or an unknown id `AIAEC_ERR_MODEL_ID`) |
| `stream/common/stream_run.h` (library-internal, not shipped) | `StreamMemReq`, `StreamPortShape` and `StreamWiring` (the reported graph), `StreamWork` (the block's tensors, action and state generation) and the run status values `STREAM_RUN_OK`, `STREAM_RUN_NOT_STARTED`, `STREAM_RUN_FAILED` (header-only, SDK-free). `ainr.h` and `aiaec.h` carry its guarded block verbatim, so each is self-contained and both compile in one unit: edit `stream_run.h`, then paste the block into both (`check-public-headers` pins the copies). The model streams, `stream_mem.h`, `graph_io.h` and `stream_check.h` include it |
| `stream/common/stream_check.h` (debug, with the `stream/common` root) | optional debug aid: `stream_check_ports(&gi.ports, ...)` and `stream_check_work(&gi.ports, &work)`, in its own archive `libstream_check.a` (`make -C stream/common`, `print-lib-path`); no product library carries it and the release board samples do not link it |

`graph_io.h`, `graph_io_*.h` and `stream_mem.h` are library-internal and not part of the set: the graph tables are compiled into the libraries and reached through `ainr_get_graph_info()` / `aiaec_get_graph_info()`. There is no product header and no build-time model binding: `make -C stream` merges the five stream archives into one customer archive (`libai_audio.a`, `print-lib-path`, `print-sources`), and `make -C stream test` force-loads it with audiolib into one program and a shared object, walks every model id (`stream/tests/test_ai_audio.c`) and audits members and exports; `ainr_bridge`, `aiaec_front` and audiolib stay separate archives.

Include roots: a product's header directory alone (`stream/ainr` or `stream/aiaec`; no `stream/aiaec/front` root; `stream/common` only for `stream_check.h`); `ainr_bridge.h` (8 / 16 kHz hosts only) also needs `stream/ainr/bridge` and the audiolib roots (`common/`, `common/include`
for `fft_wrapper.h`). An application on a frequency-domain core also includes the
`lib/ainr/**` / `lib/aiaec/**` headers its model page names. No library reads a file: the sample opens the one flat graph
file `SAMPLE_MODEL_DIR "/nvt_model.bin"` (the same name for every model, grid and N; which model.bin is delivered is controlled by the release, outside this repository) and, for AINR, loads `SAMPLE_TABLE_DIR "/fb_<cfg.sr>_<gi.n_erb>.bin"` with `ainr_erb_file_load()` (`gi` from `ainr_get_graph_info()`; `cfg.sr` is the model grid's rate) and passes the ERB tables and `n_erb` to `AinrConfig`. The release samples carry no pre-check: they size the input buffers from `gi.ports` and leave a shape mismatch with the opened graph to the accelerator SDK at `net_set` / `net_proc` (whether the SDK compares the full shape or only the size is unverified); the 48 kHz graphs of the two full NR models have identical ports, so no comparison tells them apart.
The DFN2, DeepVQE-S and Align-ULCNet library sources include no stream header; `stream/common` is on the include path of the stream `.c` files (which include `stream_run.h` and `stream_mem.h`).

- [ ] Each product's headers compile with that product's root alone, as C99 `-Wpedantic -Werror` and as C++11;
      the run-contract block of `ainr.h` and `aiaec.h` equals `stream_run.h`'s; the whole set with `stream_check.h`
      is one translation unit and keeps C linkage:
      `make -C stream/common check-public-headers` (part of `make -C stream/common test`).
- [ ] One archive serves every model id of both headers, force-loaded with audiolib and as a shared object:
      `make -C stream test`.

[返回本主題](README.md)
