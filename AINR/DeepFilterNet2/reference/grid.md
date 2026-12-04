# Choosing the grid

**The library holds no grid.** What a trained model fixes is a `DFN2GridSpec`; the application builds the `DFN2Grid` with
`dfn2_grid_make()` and passes it to every object it creates (`dfn2_state_init`, `dfn2_model_io_init`,
`dfn2_prepost_config_defaults`, the model-I/O descriptor). The same binary runs any grid the maker accepts: there is no
compile-time capacity, the pool is sized from the grid at run time. The grid, the trained model and its ERB matrices must
belong together.

The shipped model's spec is the `SHIPPED` initializer of the example under [Calling the library](frequency-api.md#calling-the-library);
`dfn2_grid_make(&grid, &spec)` returns `DFN2_GRID_OK` or the first failing status (`dfn2_grid_status_text()` names it).

**Given and derived.** The spec holds what a trained model fixes; the rest follows by formula (`dfn2_grid.h`):

| spec field | source |
|---|---|
| `sample_rate`, `n_fft`, `n_erb`, `df_bins`, `df_order`, `mask_lookahead`, `df_lookahead` | `config.ini` `[signal]` (`sr`, `n_fft`) and `[model]` (the same names) |
| `frames_per_call` | heads per accelerator call (`export_onnx.py --frames-per-call`, 1 for the shipped graph) |
| `mask_only` | 0 for the full model, 1 for the mask-only model (`export_onnx.py --mask-only`; the graph's metadata variant is `mask_only`); carried as `DFN2Grid.mask_only` |

The seven `config.ini` `[feature]` normaliser settings (`erb_norm_tau_sec`, `erb_norm_init_lo_db`, `erb_norm_init_hi_db`,
`erb_norm_scale_db`, `spec_norm_tau_sec`, `spec_norm_init_lo`, `spec_norm_init_hi`) are **not** spec fields: they are identical for
every shipped grid, so `dfn2_grid.h` fixes them as compile-time constants (`DFN2_ERB_NORM_TAU_SEC`, `DFN2_ERB_NORM_INIT_LO_DB`,
`DFN2_ERB_NORM_INIT_HI_DB`, `DFN2_ERB_NORM_SCALE_DB`, `DFN2_SPEC_NORM_TAU_SEC`, `DFN2_SPEC_NORM_INIT_LO`,
`DFN2_SPEC_NORM_INIT_HI`), equal to the `config.ini` `[feature]` values (`calibrate_norm_init.py` still estimates them for another
grid, to confirm they equal the training values -- a checkpoint that genuinely needs different ones is a new build of
`dfn2_grid.h`, not a run-time parameter).

| derived field | value |
|---|---|
| `hop`, `n_bins` | `n_fft / 2`, `n_fft / 2 + 1` (audiolib 50 % overlap sqrt-Hann framing) |
| `input_frames` | `frames_per_call + 2` (`DFN2_MODEL_INPUT_FRAMES` is 3) |
| `dfn2_stft_scale(n_fft)`, `dfn2_stft_unscale(n_fft)` | inline helpers, not grid fields: float32 `1 / sqrt(n_fft)` and `sqrt(n_fft)`, the `torch.stft(normalized=True)` factor, also `train.py`'s `analysis_scale()` for win = n_fft, hop = n_fft / 2 |
| `erb_norm_alpha`, `spec_norm_alpha` | `dfn2_norm_alpha(sample_rate, hop, tau_sec)` at the fixed `DFN2_ERB_NORM_TAU_SEC` / `DFN2_SPEC_NORM_TAU_SEC` = `train.py` `make_norm_alpha`: `exp(-(hop / sr) / tau)` rounded to three decimals, one more digit while that reaches 1.0. 0.989 for hop 512 at 48 kHz, 0.992 for hop 128 at 16 kHz and hop 256 at 32 kHz (tau 1.0 s). Derived, never given |
| `df_history`, `ring` | `df_order - df_lookahead - 1` past deep-filter taps; ring depth `max(df_order, mask + df + 1)` (mask-only `mask + 1`) |

**Validity** (`dfn2_grid_make()` returns the first failing check, in this order, and leaves the grid untouched;
`dfn2_grid_validate()` runs the same checks on an existing grid and also refuses a hand-edited derived field):

| status | rule |
|---|---|
| `DFN2_GRID_ERR_NULL` | NULL pointer |
| `DFN2_GRID_ERR_SAMPLE_RATE` | `sample_rate > 0` |
| `DFN2_GRID_ERR_N_FFT` | a size audiolib's framing builds (`ac_stft_get_mem_size()` is not 0: a power of two in [16, 8192]) with `n_bins <= 65535` (16-bit ERB spans) |
| `DFN2_GRID_ERR_N_ERB` | a positive multiple of 4 (the ERB kernel runs bands in fours and the encoder halves the band axis twice; `train.py` asks for the same), every band at least two bins: `2 * n_erb <= n_bins` |
| `DFN2_GRID_ERR_MASK_ONLY` (-14) | `mask_only` is 0 or 1 (checked before the deep-filter fields, whose rules depend on it) |
| `DFN2_GRID_ERR_DF_BINS` | in [2, n_bins), up to n_bins with `mask_only` 1 (bins above the deep filter keep the masked spectrum) |
| `DFN2_GRID_ERR_DF_ORDER` | in [1, `DFN2_GRID_DF_ORDER_MAX` = 16]; with `mask_only` 1 any value in [0, 16], stored as 0 |
| `DFN2_GRID_ERR_MASK_LOOKAHEAD` | in [0, `DFN2_GRID_MASK_LOOKAHEAD_MAX` = 2] |
| `DFN2_GRID_ERR_DF_LOOKAHEAD` | in [0, `df_order` - 1]; 0 with `mask_only` 1 |
| `DFN2_GRID_ERR_FRAMES_PER_CALL` | in [1, `DFN2_MODEL_MAX_FRAMES_PER_CALL` = 64] |
| `DFN2_GRID_ERR_NORM_ALPHA` | the fixed-tau EMA alpha (`dfn2_norm_alpha()` at `DFN2_ERB_NORM_TAU_SEC` / `DFN2_SPEC_NORM_TAU_SEC` and this grid's sample rate and hop) strictly between 0 and 1 as float32: a sample rate that rounds either alpha to 0 or 1 is refused. Since the seven normaliser settings are fixed constants now, a sample-rate sweep is the only way left to hit this |
| `DFN2_GRID_ERR_INCONSISTENT` | (`dfn2_grid_validate()`) a derived field differs from what `dfn2_grid_make()` derives, or an alpha is not in (0, 1) |

Status -8 and -13 are unassigned and are never reused (`DFN2_GRID_ERR_ERB_NORM` / `DFN2_GRID_ERR_SPEC_NORM` used to be -12 / -13;
they merged into the single `DFN2_GRID_ERR_NORM_ALPHA` = -12). Every library entry point that takes a grid runs
`dfn2_grid_validate()` and refuses an invalid one (-1 or NULL).

**RAM.** The pool follows the grid and the pair (`dfn2_prepost_get_mem_size()`, 64-bit host, bytes). The application's `AcStft` /
`AcIstft`, the ERB matrices and the registered recurrent state are not in the pool:

| grid (board table pair) | full | mask-only |
|---|---|---|
| 16 kHz, n_fft 256, n_erb 24, pair 0/0 | 44,336 | 7,504 |
| 32 kHz, n_fft 512, n_erb 28, pair 0/0 | 56,304 | 10,256 |
| 48 kHz, n_fft 1024, n_erb 32, pair 1/1 (mask-only 1/0) | 79,984 | 19,600 |

On the 48 kHz grid a deeper ring grows the full pool: 92,016 bytes at 2/3 (ring 6) and 104,048 at 2/4 (ring 7); `frames_per_call` 4 (pair 0/0, the lib holds
the four frames of heads) gives 94,576. The recurrent state the shipped graph needs is 1,280 + 30,720 floats (`h_gru` and `df_convp_history`), the application's.

**What stays compile time**: `DFN2_FEATURE_VERSION`. The full / mask-only choice is not one: it is the spec's `mask_only`, read at run time, and
`-DDFN2_MASK_ONLY` is refused by `dfn2_grid.h` with `#error`. The graph geometry (GRU rows and width, encoder channels, pathway window) is not in the
library: it is what the application registers or the board's accelerator holds, and the descriptor's six interior fields are
zero from `dfn2_model_io_descriptor_default()` and never read.

**One build, both models, and pool identity.**

- There is no variant link symbol: one set of objects (one archive) serves both models, objects built with any flags mix freely, and no
  per-variant object directory is needed. The layout version follows the grid: `dfn2_model_io_layout_version(grid)` returns 8 for the full
  model (`DFN2_MODEL_IO_LAYOUT_VERSION_FULL`) and 9 for the mask-only model (`DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY`), the version of the
  graphs the two models export.
- `DFN2_PREPOST_CARVE_VERSION` is 14 (`DFN2_STREAM_LAYOUT_VERSION` 8; `mask_only` was added to `DFN2GridSpec` / `DFN2Grid`, so every caller is
  rebuilt). The pool hash (`build_flags_hash`, FNV-1a-32) folds the whole grid: sample rate, n_fft, hop,
  n_bins, n_erb, df_bins, `df_order`, both lookaheads, history, ring, `frames_per_call`, `input_frames`, `mask_only`, the
  layout and carve versions, the feature version, the two alphas and `dfn2_stft_scale(n_fft)` / `dfn2_stft_unscale(n_fft)`. The
  seven normaliser settings are no longer in the hash at all (they are fixed constants, identical for every grid). A
  `DFN2PrepostMemReq` recorded by another grid or build is refused by `dfn2_prepost_init_ex`; query the size again.

**Board samples.** The board samples (`audio_sample/`, outside this repo) hold no grid table: each hands `{sr, fft, hop_in}` and the model id (`cfg.model_id`, `AINR_MODEL_ID_FULL` 1, `AINR_MODEL_ID_LITE` 2, `AINR_MODEL_ID_FULL_L0` 3) to
`stream/ainr/ainr.h` together with the grid's ERB tables; the model's grid table (`stream/ainr/dfn2_grids.h`) resolves the `DFN2GridSpec` row (the model's numbers: `df_order`, the lookahead pair,
`frames_per_call`; the seven normaliser values are fixed constants in `dfn2_grid.h`) and `ainr_init` refuses a grid it has no row for. The
graph's ports and the ERB table size are reported by `ainr_get_graph_info()` from the library's own table (`graph_io_dfn2.h`, keyed by (sample rate, FFT size, N); one table serves both full models, the mask-only model has its own). Every entry (`ainr_get_mem_size`, `ainr_get_graph_info`, `ainr_init`, PCM and `_freq`) refuses an N in 1..64 that has no graph row with `AINR_ERR_NO_GRAPH` (an N above 64 is `AINR_ERR_FRAMES_PER_CALL`, checked first). The graph rows: full model (`AINR_MODEL_ID_FULL`) 16 kHz / 256 N 1 and 8, 48 kHz / 1024 N 1 and 2; mask lookahead 0 model (`AINR_MODEL_ID_FULL_L0`) 16 kHz / 256 N 1 and 8, 32 kHz / 512 N 1 and 4, 48 kHz / 1024 N 1 and 2; mask-only model 48 kHz / 1024 N 1. The library reports no file name: every board sample opens `nvt_model.bin` under its `SAMPLE_MODEL_DIR`, and the release decides which graph is delivered. The pipeline example mains (`pipelines/dfn/dfn_example_args.h`) keep a table of their own and
pass a row to `dfn2_grid_make()`. The three rows below are the defined grids; the board catalog and the example mains
have two of them, without 32000 / 512, because the AEC in front of the model has no 32 kHz grid; the mask-only model differs in
its df lookahead (see its row in the second table):

| model sample rate | FFT size | n_erb | df_bins | mask / df lookahead | state |
|---|---|---|---|---|---|
| 16000 | 256 | 24 | 96 | 0 / 0 | quality unmeasured |
| 32000 | 512 | 28 | 96 | 0 / 0 | provisional, no model trained |
| 48000 | 1024 | 32 | 96 | 1 / 1 | shipped |

`--n-erb` and `--df-bins` are never flags (the row gives them), and a pair outside the table is refused with the list of accepted
ones. Defaults are 48000 and 1024.

| sample | how the grid is chosen |
|---|---|
| `alg_ai3_dfn.c` | `--sample-rate <Hz>` and `--fft-size <n>`: the stream's rate is the model's rate. A token that begins `--sample` or `--fft` and is not one of these (`--sample-rate=16000`, `--samplerate`) prints the usage and exits 2 instead of running the default grid. The lite model is the same file linked against the same archive with `-DSAMPLE_MODEL_ID=2` (`cfg.model_id = AINR_MODEL_ID_LITE`): same flags and rule, with the mask-only table (`mask_only` 1, `df_order` 0 and `df_lookahead` 0 in every row; 48000 / 1024 is 1 / 0). No lite archive, no lite build, no separate object directory |
| `alg_ai3_aec_dfn.c` | `--ai-sample-rate <Hz>` and `--ai-fft-size <n>` choose the model grid; `--sr` stays the host rate (when absent it follows the model's rate). The configuration `{sr, fft, fft / 2}` goes to `ainr_get_mem_size_freq()` / `ainr_init_freq()`. Host rate equal to the model's: the AEC's spectra go straight into `ainr_*_freq`. Any other rate goes through `AinrBridge` (`stream/ainr/bridge`), which serves the 48000 / 1024 model and a host at 8000 or 16000, and is otherwise refused with a message before the NPU is set up (exit 1). A pair the catalog does not have (32000 / 512, for one) is refused with the accepted list (exit 2). A misspelt token that begins `--ai` exits 2. The graph is `nvt_model.bin` under the sample's `SAMPLE_MODEL_DIR`; the sample has no `--quant8` / `--quant16_8` (the quantization is bound by the product build) |
| `uvc_ai_nr_stream.c` | The host is fixed at 16 kHz / fft 256 / hop 128 and the sample runs its own `AcStft` / `AcIstft`. `--ai-sample-rate <Hz>` and `--ai-fft-size <n>` choose the model grid (hop = fft / 2, N = 1; defaults 48000 and 1024); the configuration goes to `ainr_get_mem_size_freq()` / `ainr_init_freq()`. 48000 / 1024 runs through `AinrBridge` (`stream/ainr/bridge`), 16000 / 256 directly on the host spectra (full model only); any other pair is refused with the accepted list before any SDK call (exit 2). Output delay through the bridge is its added delay (with L = `AinrGraphInfo.queue_frames`) plus one host hop, directly (`queue_frames` + 1) host hops; for the catalog's default full model that is 800 samples (50.0 ms) through the bridge (629, 39.3 ms, for the lite model) and 128 samples (8.0 ms) directly. The sample prints the value it computes at start. The graph is `nvt_model.bin` (the release delivers the one for the chosen grid) and the ERB matrix file (`fb_48000_32.bin` or `fb_16000_24.bin`) is that of the chosen grid |
| `uvc_audio_live2a.c` | 48 kHz only, no flags: the fixed `{48000, 1024, 512}` goes to `ainr_*_freq`; the pipeline's 16 kHz spectra reach the model through `AinrBridge` (`stream/ainr/bridge`) |

The samples take the port shapes and the recurrent-state shapes from `AinrGraphInfo.ports` (the core library knows none):
`h_gru` `[1,5,1,256]` (mask-only `[1,3,1,256]`) and `df_convp_history` `[1,64,5,df_bins]`. They register nothing: the accelerator
holds the state, each state input and its `*_out` output are bound to one buffer. Before every accelerator run a sample compares
the block's `StreamWork.state_generation` with the value at its last zeroing and, when it differs, reloads quantized zeros into the
state input buffers. The sample keeps no failure flag of its own: it closes the block with a run status (`ainr.h`; 0 every head
written, `STREAM_RUN_NOT_STARTED` nothing ran, anything else a started run that failed) and the library advances the generation for a
started run that failed. A sample refuses to start when the port counts of the opened graph differ
from those of `AinrGraphInfo.ports` (or exceed its arrays), or when a state pair does not have `zero_point` 0 at both ends. The release samples
run no further port check: every input buffer, the states included, is sized from `AinrGraphInfo.ports` and that shape is what the sample
describes to the accelerator, so a graph with other shapes is left to the accelerator SDK at `net_set` / `net_proc`; whether the SDK
compares the full shape or only the size is not verified. No port comparison tells apart the 48 kHz graphs of the two full models
(identical ports) or a reorder of same-shape states.

**The ERB matrices.** No library reads a file. `AinrConfig` (and `DFN2StreamConfig`) take two `const float` pointers (`AinrConfig` also `n_erb`, the band count `AinrGraphInfo.n_erb`), forward
bin-major `[n_bins][n_erb]` and inverse band-major `[n_erb][n_bins]` (float32, `n_bins * n_erb * 4` bytes each: 65,664 on the
48000 / 1024 / 32 grid), which the application loads, owns and keeps alive for the context's life; the library checks them at init
(finite and not negative forward table, inverse a partition of unity: entries in [0, 1], every bin summing to exactly 1.0f) and refuses
NULL or invalid tables, and an `AinrConfig.n_erb` other than the grid's, with `AINR_ERR_ERB_TABLES` (the pool unwritten). The producer is `export_erb_matrix.py --output-dir DIR --format bin` (also written by
`--format all`): `erb_matrix.bin` holds `int32 n_bins`, `int32 n_bands`, `float32` forward `[n_bins][n_bands]`, `float32` inverse
`[n_bins][n_bands]`, little-endian, 8 + 2 * 65,664 bytes on the 48000 / 1024 / 32 grid; both matrices are bin-major.

The file is renamed `fb_<sr>_<n_erb>.bin` (for example `fb_48000_32.bin`; `<sr>` is the model grid's rate, not the host's) and is the
one ERB format of the board samples and the pipeline example mains. The board samples build its name as
`fb_<cfg.sr>_<gi.n_erb>.bin` (`cfg.sr` is the model grid's rate: a bridge sample on a 16 kHz host uses 48000; `gi.n_erb` comes from `ainr_get_graph_info()`, before `ainr_init`), open it under `SAMPLE_TABLE_DIR` (default
`/mnt/sd/audio_model/tables`) and load it with `ainr_erb_file_load(path, gi.n_bins, gi.n_erb, erb_fwd, erb_inv)` of the header-only
`stream/ainr/ainr_erb_file.h`: it checks the header against `n_bins` and `n_erb`, requires the file to end after the two matrices,
and transposes the stored inverse to band-major while reading. The pipeline example mains take the same file as `--erb FILE`; without
it a unit ERB partition runs, which serves the fail-open smoke run only, and the main prints a notice. This repo holds no board run of
these samples.

**Tests and pipelines.** The tests choose their grid when they are built, through a header of their own, not through the library:
`AINR/tests/dfn2_test_grid.h` and `pipelines/dfn/tests/dfn_test_grid.h` (`-DDFN2_GRID_KHZ=16|32|48`, with `-DDFN2_MASK_LOOKAHEAD` /
`-DDFN2_DF_LOOKAHEAD`; `dfn2_test_grid()` and `dfn_test_grid()` return the `DFN2Grid`). They give the macros that size the tests'
fixed arrays and sweep grids and pairs; they are test scaffolding only, and the pair they default to is 1/1 for every preset, which is
not the board table's 0 / 0 for 16 and 32 kHz. The pipeline glue (`dfn_hop`) and the example
mains hold no build-time grid: the `DFN2Grid` travels in `DfnHopPoolPlan.stream_cfg.grid` (a `DFN2StreamConfig`; the example mains run the model stream), and the example mains build it from
`--ai-sample-rate` / `--ai-fft-size` and the table above.

**Limits.** The rate bridge (`stream/ainr/bridge/ainr_bridge.c`) is written for the 48 kHz model and refuses another (see
`pipelines/dfn/README.md`); the pipelines and their Python twin are verified on the shipped grid only. Shapes quoted elsewhere in
this README (`(1,1,3,32)` and so on) are the shipped grid's. Tests: `../tests/test_dfn2_grid.py` (every refusal and status code, the
derived fields, `make` agreeing with `validate` over a sweep of sample rates, `dfn2_norm_alpha` against `train.py` bit for bit, the
overflow-free `n_erb` check under UBSan, C against Python from one binary on every grid), `../tests/test_dfn2_runtime_grid.py` (the
whole chain on every grid and pair, pool identity of both models against an independent Python mirror of the layout, no grid in
the library), `../tests/test_dfn_lookahead_link.py` (one build links and runs both models), `../tests/test_dfn2_prepost_c.py`, `../tests/test_c_prepost.c`,
`../tests/test_nn_chains.c`.

[返回本主題](../README.md)
