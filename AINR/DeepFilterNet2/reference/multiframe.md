# Multi-frame export

`export_onnx.py --frames-per-call N` (default 1, at most 64 as in the C host) writes a graph that runs N
frames per invocation, for an accelerator where one call per hop costs more
than one call per block of N hops. N > 1 works at any `mask_lookahead` and adds no latency. `--frames-per-call 1`, or no option, writes the same
ONNX and JSON bytes as before the option existed.

| | one frame per call | N frames per call |
| --- | --- | --- |
| `erb`, `spec` | `(1,1,3,32)`, `(1,2,3,96)` | `(1,1,N+2,32)`, `(1,2,N+2,96)`, frames `[t-(2-M) .. t+N-1+M]` |
| `erb_mask`, `df_coefs`, `df_alpha` | heads of frame `t` | heads of frames `t .. t+N-1`, oldest first |
| `h_gru`, `df_convp_history` | `(1,5,1,256)`, `(1,64,5,96)` | unchanged |
| metadata | — | `frames_per_call`, `chunk_window_alignment`; `input_feature_frames` = N+2, `output_frames_per_invocation` = N |

Head `i` reads the three window frames starting at slot `i`, exactly the
one-frame window of frame `t+i`. The three GRUs run over the N frames as one
sequence (one GRU node per layer, as for N = 1) and `h_gru_out` is the hidden
state after the last frame. `df_convp_history_out` is the last five frames of
the pathway input: the kept history and the new frames for N < 5, the new
frames for N = 5; for N > 5 the last five frames of the DF input convolution
are computed from their own slice of the `spec` window, so the state output is
a convolution result and not a Slice (the in-place rule above; the same
multiply-adds as one convolution). Every other layer works on one frame at a
time. Fed in chunks of N with the state carried between calls, the graph equals
the one-frame graph fed frame by frame. `onnx_streaming_contract.py`
(`validate_frames_per_call`) refuses a graph whose `frames_per_call` disagrees
with its window and head shapes, and a one-frame graph that records one.

`inference.py calib --frames-per-call N` exports the N-frame graph and records
its invocations (`--frames` counts invocations, the report records
`frames_per_call`).

The C host takes N as `DFN2GridSpec.frames_per_call` (1..64, a run-time field; `DFN2_GRID_ERR_FRAMES_PER_CALL` otherwise),
with the lookahead pair:

- the window holds `N + 2` frames: the call's N frames and the two before them, and its heads are the frames `T - N + 1 - M .. T - M`
  (T the newest frame of the call). With N > 1 the stream's packet entries take the N frames at once (N * `n_bins` per plane) and call
  `pre_frame` N times; the Nth returns 1, so every block has a job, at any M. `dfn2_model_io_frame_slot()` names the slot of the last pushed
  frame (N > 1: its position in the call). The first block's first M heads belong to frames before the stream start: `post_frame` discards
  them while the clock is below M, their output is silence, and only the accelerator's state has seen M more frames than at N == 1;
- `views()` publishes N heads per tensor, `validate_run()` checks them all once, and the stream calls `post_frame` for each of the N frames in order,
  so the output is the N == 1 stream with no shift:
  latency `1 + M + D` hops (`dfn2_prepost_latency_frames(grid)` + 1; 2 hops at 16 kHz / 256, 128 samples, also at N = 8).
  The first `M + D` frames of a stream carry no spectrum (the packet entry returns how many of the N have one). A refused run
  zeroes the registered state and advances the generation once, and the stream posts all N frames with `post_frame_identity()` (the noisy spectrum);
- `DFN2ModelIoDescriptor` keeps its 18 fields and 72 bytes: N is
  `input_frames - 2` (`input_frames` = N + 2, metadata `input_feature_frames`),
  so `dfn2_model_io_descriptor_validate()` refuses
  another N, and a descriptor made for the one-frame graph (`input_frames` = 3)
  is refused by a grid of N > 1;
- N is folded into the pool hash (a pool of another N is refused) and into the pool
  size (the block staging holds N frames; 64-bit host). The pipelines' `dfn_hop` and the Python twin are
  one-frame units, and they refuse N > 1.

The full model's layout version (`dfn2_model_io_layout_version(grid)`, `DFN2_MODEL_IO_LAYOUT_VERSION_FULL`) stays 8: it names the state tensors, which N
does not change, and the window and head shapes carry N through `input_frames` in
the descriptor and `frames_per_call` in the metadata.

Tests: `../tests/test_dfn2_frames_per_call.py` (wrapper and exported graph
streamed in chunks against the one-frame graph, all pairs; a wrong state carry
fails; metadata and validator; calibration) and
`../tests/test_dfn2_frames_per_call_c.py` (the block host against the
one-frame host, byte for byte and with no shift, with a stand-in accelerator; reset, refusal, contract;
the 72-byte descriptor through a grid of either N; the packet host at `mask_lookahead` 1 and 2 against the one-frame reference: `../../../stream/ainr/dfn2/tests/lookahead_blocks.c`).

## Mask-only (stage 1)

The cascade is stage 1 (ERB mask over the full band) then stage 2 (deep filter on the low bins, blended by `alpha`). The
mask head does not depend on the deep-filter decoder, so the same checkpoint can run stage 1 alone:

- `python3 inference.py --model ... --input a.wav --output out.wav --mask-only` writes `out.wav` (full) and
  `out_mask_only.wav` (stage 1, `model.compose_mask_only`). `--input-dir/--output-dir` does the same per file.
- `python3 export_onnx.py --model ... --output m.onnx --mask-only` and `inference.py calib ... --mask-only` write the
  stage-1 graph: inputs `erb`, `spec`, `h_gru` `(1, 3, 1, 256)`; outputs `erb_mask`, `h_gru_out`. The deep-filter decoder
  (two GRU layers, `df_skip`, `df_out`, `df_fc_a`, `df_convp`) and `df_convp_history` are gone: 5 GRU nodes become 3. The
  encoder keeps `df_conv0`, `df_conv1` and `df_fc_emb` (their output feeds the embedding the ERB decoder reads), so the
  grouped linear of `df_fc_emb` stays in the graph. Metadata: `variant: mask_only`, `state_layout_version` 9,
  `df_lookahead` 0.
- C: set `DFN2GridSpec.mask_only` = 1 (0 = full model; any other value is `DFN2_GRID_ERR_MASK_ONLY`; the grid carries it as `DFN2Grid.mask_only`). It is a run-time field: one set of objects serves both models, with no build switch and no link symbol, and `dfn2_model_io_layout_version(grid)` returns 9 for the mask-only model (`DFN2_MODEL_IO_LAYOUT_VERSION_MASK_ONLY`) and 8 for the full one. The state, the accelerator boundary structs and the
  descriptor shrink accordingly, and the output is `noisy * (mask @ erb_inv)` of the head frame, `grid.mask_lookahead`
  frames behind the input. The grid's `df_lookahead` must be 0 (`DFN2_GRID_ERR_DF_LOOKAHEAD` otherwise), `df_order` is range-checked ([0, 16]) and stored as 0, and `df_bins` may reach `n_bins` (the full model needs `df_bins` < `n_bins`). The final attenuation-limit mix (`--atten-lim`, `dfn2_prepost_set_atten_lim`) stays and acts on
  the stage-1 output in Python and in C. `../tests/test_dfn2_mask_only_c.py` compares it with numpy.
- Board sample: `alg_ai3_dfn.c` (`audio_sample/`, outside this repo) linked against the same archive as the full model (`make -C stream/ainr`) and built with `-DSAMPLE_MODEL_ID=2` (`cfg.model_id = AINR_MODEL_ID_LITE`) is the sample for this graph; the sample has no lite-specific code, and there is no lite archive or separate object directory. It binds I/O layout 9: inputs
  `erb, spec, h_gru` (h_gru is `(1, 3, 1, 256)`), outputs `erb_mask, h_gru_out`. The sample opens the graph as `nvt_model.bin` under its `SAMPLE_MODEL_DIR` (the same flat name for every model; the release decides which graph is delivered), and the output goes to `/mnt/sd/audio/output/ai3_ainr_m2/` (model ID 2). Its grid comes from
  `--sample-rate` and `--fft-size` (see [Choosing the grid](grid.md#choosing-the-grid)); not run on a board from this repo.

No retraining: the quality of stage 1 alone is whatever the jointly trained mask gives (not measured here).

[返回本主題](../README.md)
