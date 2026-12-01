# 建置與板端

## Board-side verification checklist

Before trusting a board integration in production, verify
each of the following on-target. Most of these are properties of the
**caller's** allocator/integration code, not of the libraries themselves — a library only checks what it
can observe from inside a single call
(alignment of the pointer it was handed, the `bytes` count it was told,
the `expected` descriptor if one was passed); it has no visibility into the
platform allocator, DMA engine, or power state behind that pointer.

- **16-byte alignment**: every pool pointer is aligned exactly as
  the size query reports (16 today). `aec_init_ex()` and `aec_init()` reject a
  misaligned `mem` argument, but only if one is actually passed in
  misaligned — the platform allocator itself must honor the alignment it
  was asked for.
- **Exact-bytes accounting**: the block handed to each init
  really is at least the queried bytes USABLE — verify the allocator's own
  bookkeeping (e.g. an internal header carved out of the block it hands
  back) doesn't silently shrink the usable region below what was requested.
- **Region non-overlap**: the pools are not aliased with any other
  allocation, DMA buffer, or another instance's pool — every
  sub-module pointer inside a pool is a raw pointer into it, not a copy,
  so an overlapping region is silent memory corruption, not a caught error.
  The NR/synthesis block, the flow's pool, each lane and the estimator (or the `Aec` block) must not overlap each other.
- **Exclusive lifetime**: nothing else reads or writes a pool for the
  entire lifetime of its handle, from `init` through
  the matching `destroy` — no other task, ISR, or DMA
  transfer touches it concurrently.
- **Cache coherence / DMA ownership**: if `mic`/`ref`/`out` (or the pool
  itself, on a non-cache-coherent platform) cross a DMA boundary, the
  board's own cache-maintenance operations (clean/invalidate) run at the
  correct points. These libraries have no notion of cache lines or DMA and
  perform none of their own — the per-hop calls assume `mic`/`ref`
  are already CPU-visible on entry and that `out` is fully written before
  any DMA-out on it begins.
- **Allocator-failure / partial-init rollback**: confirm the caller's own
  rollback path is correct for a `platform_alloc()` failure BEFORE any
  init is ever called, and for an init that fails after another succeeded (the AEC built, the denoiser
  refused: destroy the AEC and free the pool) — each init never partially
  commits (every rejection path returns `NULL` before writing into `mem`),
  so there is nothing on ITS side to roll back, but the caller's own
  pool-acquisition failure handling is not something a library can verify.
- **Reset / reconfigure / double-destroy / power-resume**: exercise
  the paired reset (`aec_reset()` (the 4-channel array resets its lanes, estimator and gain stage with it), `anr_reset()`, `ac_istft_reset()` and any
  neural stage reset — echo-path change), a full destroy-then-
  re-`init` on the SAME pool (config change), calling
  `destroy` twice in a row (must be a safe no-op the
  second time — see ["Teardown order"](memory.md#teardown-order) above), and a power-suspend/resume
  cycle if the target platform has one (these libraries have no notion of
  power state themselves; confirm the pool's contents survive whatever the
  platform does across suspend, or re-`init` from scratch on resume
  if they don't).
- **Allocator-hook trace of init→destroy (zero-heap)**:
  with a runtime allocator-hook/interposer (the style `lib/aec`'s and
  `audiolib`'s own zero-heap tests use), confirm NO `malloc`/`calloc`/
  `realloc`/`free` call happens between the last `init` returning and the
  first `destroy` returning, ON YOUR
  ACTUAL TARGET BUILD — NE10 is zero-heap end-to-end
  (vendored patch P0001; see "Two Versions" in
  [建置與診斷](../../../pipelines/reference/build.md)), but that is a
  property of THIS repo's reference builds, not a substitute for verifying
  your own board's build.
  **Include the logging path in this trace**: on the default (stdio-
  enabled) producer builds, a rejected init only
  ever touches `stderr` (no heap symbol involved), so it does not itself
  break a zero-heap trace — but if the target forbids the stdio symbol set
  outright (not just heap use), build with `NO_STDIO=1` ([above](memory.md#no_stdio1--building-without-libc-stdio)) so even
  that `stderr` reference is compiled out, and re-run the same audit
  against that build (`make BACKEND=<b> audit-no-stdio` is the static,
  `nm`-based version of this same check — see [above](memory.md#no_stdio1--building-without-libc-stdio)).

## Cross-compile / board build

The board deliverable is built with `make publish BACKEND=ne10` and consumed
from the stable `dist/ne10/current/` path — immutable, content-addressed
release dirs where `MANIFEST.txt` is the deterministic build-config record
(flags, tool identities, per-file SHA-256; byte-verified on every
republish, and it deliberately carries no commit/date so the same release
id always has the same MANIFEST bytes) and the append-only `ATTEST/`
directory records provenance.

`ATTEST/` is **one-event-one-file**: exactly one new
`attest-<utc>-<commit>[-dirty]-<seq>.txt` per publish event, including
idempotent republishes of an already-published release. The file is
installed atomically with a write-temp + `link(2)` no-clobber step (the
kernel-level equivalent of `O_CREAT|O_EXCL`) — a same-second name collision
(same UTC second, same commit) regenerates the event id with the next
`<seq>` and retries, so an existing attestation is **never** overwritten.
Each attestation's `event_id` is embedded inside the file, and it records a
**full 40-hex git commit OID** plus a dirty flag for **this repo AND all
three producers** (audiolib, lib/aec, lib/nr) — "which exact checkout
of the whole stack published this" lives here, not in MANIFEST.

`publish` **refuses by default**, checking tracked and untracked state as
two independent dimensions, when this repo or any of the three
producers (a) has uncommitted **tracked** changes, (b) contains **any
untracked, non-ignored file** (gitignored build output is excluded by
design and is never part of this provenance), or (c) isn't a git checkout
at all (commit unknown) — `make publish` FATALs and names exactly the
offending repo(s) *and* dimension. Case (c) is refused
**unconditionally**: no combination of `ALLOW_DIRTY_PUBLISH`/
`ALLOW_UNTRACKED_PUBLISH` admits an identity-less checkout, for this repo
or any producer — without a commit OID neither the tracked diff nor the
untracked enumeration can be named for it, so there is no escape hatch to
offer. `ALLOW_DIRTY_PUBLISH=1` admits tracked changes on an
otherwise-identified checkout — pass it to publish anyway; the deviation
is then recorded in the attestation (`allow_dirty_publish=1`) together
with a `dirty_diff_sha256` per dirty repo (sha256 of that repo's `git diff
--binary HEAD`). `ALLOW_UNTRACKED_PUBLISH=1` separately admits untracked
files, recording `allow_untracked_publish=1` plus an
`untracked_tree_sha256` per repo that had one — sha256 over sorted,
FIXED-FIELD per-file records (the `hash_untracked()` helper in
`../pipelines/Makefile`) in which every variable-length value — path, symlink target,
file content — is itself hashed before being placed in the record, so two
records can never be confused by naive concatenation (a raw "path target"
join is collision-prone: `"a b"->"c"` vs `"a"->"b c"` would otherwise
encode identically). Any `stat`/`readlink`/`shasum` failure, or a path
that is neither a regular file nor a symlink (an embedded git checkout, a
fifo, ...), downgrades that entry to an unhashable record, which is
**always** a hard FATAL naming the path rather than an empty or
best-effort hash (fail-closed) — a publish never proceeds as though it
could account for a source it can't. The two flags are orthogonal —
either, both, or neither may be needed for a given publish.

This repo's own untracked check is **whitelisted by prefix**: any path
starting `AINR/GTCRN/` or `AINR/gtcrn_github/` never counts against a
publish here (neither the refusal nor the provenance hash). The three producers get **no such
whitelist**: an untracked file there is always a violation.

**Attestations are UNSIGNED**: they provide traceability, not authenticity
— anyone with filesystem access could forge one, so do not treat `ATTEST/`
as tamper-proof under an attacker model. `MANIFEST.txt` byte-verification
(performed automatically on every republish) is the actual integrity
check; `ATTEST/` is the provenance log.

`make -n|-q|-t ... publish` (dry-run / question / touch mode) is fully
zero-write — each flag takes a
different path, but none of the three ever create `dist/`, take the
publish lock, stage/attest anything, or change an artifact's mtime. This
also holds for **combined** flags (e.g. `-nt`, `-tq`, `-nqt`): `-t` is
checked **first**, so any invocation that includes it takes the touch
no-op path regardless of what else is set — recursing for `-n` first
would hand a child `make` both flags together, and GNU make then really
applies touch semantics to the child's own targets, which is exactly the
real write this ordering exists to prevent. `-n` **prints** what a real
publish would run (recurses into a print-only child, same as any other
target, when `-t` is not also set); `-q` **answers via its exit status
alone** (question mode's documented "needs updating" reply — `publish` is
phony, so it always would run — with no output and no recursion); `-t`
(alone or combined) is an **explicit no-op**: one note printed to stdout
and exit 0, with no recursion. `OBJ_ROOT=`/`BIN_ROOT=` relocate this
repo's own keyed obj/bin build trees (default: `obj/`/`bin/` under
`../pipelines/`) — like `DIST_ROOT=`, these
are isolation-test knobs for running scratch-directory builds, not part of
the build's config identity (CFG_SIG).

The `current` symlink is swapped via a rename(2)-atomic helper
(`audiolib/common/tools/atomic_symlink_swap.c`, built at publish time with the
host compiler `HOSTCC`), and `publish` takes its per-backend lock BEFORE
building anything, so concurrent publishes serialize fully. When
cross-compiling, pass
the **full toolchain, not just CC** — BACKEND=ne10 compiles one C++ TU
(NE10's generic-radix kernel), so a partial override would mix host-built
C++ objects into a cross build and then try to link ARM objects with the
host driver:

```bash
make publish BACKEND=ne10 \
     CC=aarch64-linux-gnu-gcc \
     CXX=aarch64-linux-gnu-g++ \
     AR=aarch64-linux-gnu-ar \
     RANLIB=aarch64-linux-gnu-ranlib \
     EXTRA_CFLAGS='-mcpu=cortex-a53'      # or -mcpu=cortex-a73
```

Guard rails (all four repos):

- **CC/CXX target-coherence check**: every BACKEND=ne10 build compares
  `$(CC) -dumpmachine` against `$(CXX) -dumpmachine` and hard-fails on
  mismatch (exactly the partial-toolchain mistake above). `TOOLCHAIN_CHECK=0`
  skips it (participates in the config signature).
- **`CFLAGS=`/`CXXFLAGS=`/`LDFLAGS=`/`CPPFLAGS=`/`FP_POLICY=` cannot be
  overridden on the make command line** — doing so would silently drop the
  repo-pinned flags (`-ffp-contract=off`, `-fno-math-errno`, backend defines, `NO_STDIO`); the
  build errors out and points at `EXTRA_CFLAGS`/`EXTRA_LDFLAGS`, the two
  supported hooks. `EXTRA_CFLAGS` containing `-Ofast`/`-ffast-math`/
  `-ffp-contract=` is likewise rejected by the FP-policy conflict gate.
- **C++ runtime comes from the C++ driver** (`libstdc++` on GNU/Linux gcc,
  `libc++` on macOS/clang) — there is no hardcoded `-lc++`, so GNU
  toolchains link cleanly.

**Board sample build notes.** The board samples live outside this repository and are built from the same
library sources. Their build lists drop `fix_gain.c` and the `third_party/gain` include path (the
samples apply their input gain with a small `InputGain` helper over `sk_scale_f32()` and `sk_clip_f32()`).
The DeepFilterNet2, Align-ULCNet and DeepVQE-S libraries are frequency domain only: the sample builds its own `AcStft` / `AcIstft`
(audiolib's framing, so the board build list must include `audio_stft.c` and `audio_window.c`) and hands spectra to the library. No
grid or lookahead pair is a build setting, so no model-grid `-D` flag belongs on a compile line. The grid is a run-time value: a sample
passes `{sr, fft, hop_in}` (`AinrConfig` / `AiaecConfig`; DFN2 adds its grid's ERB tables and their band count `n_erb`, below) to its model stream, which resolves the grid and
`N = hop_in / (fft / 2)` and reports the stream timing in the `AinrInfo` that `ainr_init()` fills (`queue_frames`, `mask_lookahead`; `aiaec_init()` reports nothing;
no graph path, no port list). The graph file and its wiring (signal, head and state shapes, one row per registered
`(model, sr, fft, N)`, DFN2 also per `mask_lookahead`) are the sample's model configuration: the per-graph tables `graph_io_<model>.h` next to each library (`stream/ainr/graph_io_dfn2.h`,
`stream/aiaec/graph_io_{deepvqes,alignulcnet}.h`; header-only, not included by `ainr.h` / `aiaec.h`) and the shared helper
`stream/common/graph_io.h` (row expansion, state pairing, the `stream_check_ports()` call, buffer sizing, the check of every block's work
against the row; tested by `make -C stream/common test-graph-io`). `stream/common/stream_run.h` (the block's `StreamWork` and the run status values) is included by `ainr.h` and `aiaec.h`: it adds a header, no source and no link input. A sample adds `-I stream/common -I stream/ainr` (or `stream/aiaec`) and compiles
`stream/common/stream_bind.c` for the checker; the stream libraries do not. The AI3 samples carry compile-time `#define FLOAT_IN 0` / `FLOAT_OUT 0` (default off) that let the NPU quantize the inputs and dequantize the heads; set both alike (a mixed setting only warns), see `docs/maintenance/graph-wiring.md`. The pool comes from the stream's `*_get_mem_size()` (`StreamMemReq`: `bytes`, `alignment`, declared in
`stream/common/stream_mem.h`), and a
configuration, model or pool that is not registered or is too small is refused at run time, before any SDK call. The one DFN2 variant flag is
`-DDFN2_MASK_ONLY`; every DFN2 unit of a build must share it (mixed units do not link). The pipeline units (`dfn_hop.h` over `stream/ainr/dfn2/dfn2_stream.c` and `stream/ainr/bridge/ainr_bridge.c`, which needs `-I stream/ainr/bridge -I stream/common` when compiled from source and is a member of `libaudio_pipeline_dfn.a`) hold no grid and no pair either: the application puts its `DFN2Grid` in `DFN2StreamConfig.grid`. The analysis and
synthesis scales and the overlap-add mode are part of each library's framing contract (see its header or README): the model streams take
and return audio-scale spectra (the default `AcStft` / `AcIstft` scales of 1) and convert to the model scale internally, and the
DFN2, Align-ULCNet and DeepVQE-S samples synthesize with `AC_OLA_ACCUMULATE`.

A sample supplies `sr`, `fft` and `hop_in` (and DFN2's ERB tables); the stream selects the rest. For DFN2 that is the grid row (the model's
`df_order`, lookahead pair, `frames_per_call` and the normaliser values of `config.ini`). The stream accepts any N of 1..64 (`*_ERR_FRAMES_PER_CALL`
beyond that); a configuration without a `graph_io_<model>.h` row has no graph and is refused by the sample (`GRAPH_IO_ERR_NO_ROW`) before any SDK call.
Each row carries the graph file's path under the model directory: DFN2 `dfn2/nvt_model_<sr/1000>k_n<N>.bin` (the `mask_lookahead` 0 model
under `dfn2_l0/`, the lite model under `dfn2_lite/`), DeepVQE-S and Align-ULCNet one file per model, `deepvqes/nvt_model.bin` and
`alignulcnet/nvt_model.bin` (the port check after opening refuses a graph of another grid or N). The sample opens `SAMPLE_MODEL_DIR "/" cfg.file`
(sample macro, default `/mnt/sd/audio_model/16x16`; the quantization folder is the sample's choice).

The board registers no recurrent state (the DFN2 `gru_hidden` / `df_convp_history` pairs and the Align-ULCNet and DeepVQE-S state views
stay NULL / 0): the accelerator keeps it. A sample therefore reads the library's state generation before every accelerator run
(`dfn2_prepost_state_generation()`, or `dfn_hop_state_generation()` through the hop glue; `ulcnet_prepost_state_generation()`; `deepvqe_prepost_state_generation()`) and, when it differs from the last value it
saw, reloads quantized zeros into the accelerator's state input buffers (the first M blocks of DFN2 with `mask_lookahead` M >= 1 carry no job and do not move it; the
accelerator's state is quantized zero when the generation is first read). The start value differs per library (1 for DFN2,
0 for Align-ULCNet and DeepVQE-S), so compare, never assume.

No DFN2 library reads a file. The sample loads the ERB matrices of the grid and passes them in `AinrConfig.erb_fwd` / `erb_inv` and their band count in `AinrConfig.n_erb` (the `n_erb` out-parameter below; the tables are borrowed for the
context's life; `get_mem_size` does not read them): `graph_io_dfn2_erb_file(model, sr, fft, &n_erb)` gives the name `fb_<sr>_<n_erb>.bin`,
`stream/ainr/dfn2_erb_file.h` (`dfn2_erb_file_load(path, n_bins, n_erb, erb_fwd, erb_inv)`, directory `SAMPLE_ERB_DIR`, default `/mnt/sd/dfn2_blobs`)
reads it. The file has the layout of the DFN2 exporter's `erb_matrix.bin` (`export_erb_matrix.py --format bin`): int32 `n_bins`, int32 `n_bands`, the
forward matrix, the inverse matrix (float32; both `[n_bins][n_erb]`, bin-major); the loader refuses another header or size and bytes after the two
matrices, and transposes the inverse to band-major `[n_erb][n_bins]` while reading. `ainr_init()` returns `AINR_ERR_ERB_TABLES` (the pool unwritten) for NULL tables, an `n_erb` other than the grid's, a
forward value that is not finite or is negative, or an inverse that is not a partition of unity (every entry in [0, 1] and every bin's band weights
sum to exactly 1.0f, as `export_erb_matrix.py` checks after it writes). The checkpoint, the ERB file and the graph file must be the ones trained
for the chosen grid and pair.

The DeepVQE-S graph ends before the model's last conv (`ccm_up`); the library runs that conv on the CPU, and its weights are the
second file next to the graph. The exporter (`export_onnx.py`, and `inference.py calib`, which exports the graph too) writes
`<graph stem>.ccm_up.bin` beside the graph and records its file name, shape and sha256 in the graph's JSON (`host_weights.ccm_up`).
On the board it goes next to the graph as `deepvqes/ccm_up.bin` under the sample's model directory
(`GRAPH_IO_DEEPVQES_CCM_UP_FILE` in `stream/aiaec/graph_io_deepvqes.h`). `stream/aiaec/deepvqe_ccm_up_file.h`
(`deepvqe_ccm_up_file_load(path, weights)`, header-only) reads it into a buffer of `DEEPVQE_CCM_UP_FILE_FLOATS` (13824) floats: int32 36, 32, 4, 3, then
that many float32 weights in `[output][head channel][time oldest first][frequency]` order, and nothing after; the loader refuses another header, a short file and
trailing bytes. The sample passes the buffer in `AiaecConfig.ccm_up_weights` (borrowed for the context's life; `aiaec_get_mem_size` does not read it);
`aiaec_init()` returns `AIAEC_ERR_CCM_UP_WEIGHTS` (-11) for NULL or a non-finite weight, after the N check and before the pool check. Align-ULCNet does not read it.
The file must come from the same export as the graph: nothing on the board can check the pairing, the JSON hash is the check
(`AIAEC/DeepVQE_S/check_export.py` does). An equalized checkpoint (`equalize.py`) exports both files from the new checkpoint.
The conv costs 36 x 32 x 12 x (bins + 1) / 2 multiply-adds per hop on the CPU: about 0.9 M at 16 kHz / 256, 1.78 M at 16 kHz / 512 and 3.55 M at 48 kHz / 1024.

## Compile flags (`EXTRA_CFLAGS`)

`../pipelines/Makefile` passes `EXTRA_CFLAGS` through to the `lib/aec` and
`lib/nr` sub-builds *and* this pipeline's own compile, so one invocation
reaches every `.o`. There are no optional performance flags.

No manual `make clean-libs` is needed when switching `EXTRA_CFLAGS` (or
`BACKEND`/`WERROR`): objects are flag-keyed — each distinct combination
of `BACKEND`/`CFLAGS`/`EXTRA_CFLAGS`/`WERROR` lands in its own hash-named
object directory (`obj/<backend>-<config-hash>/`, both under
`../pipelines/` and independently in `lib/aec`'s and `lib/nr`'s own
Makefiles), so a flag change
always compiles fresh objects into a fresh directory instead of reusing a
stale `.o`. Two builds with different flags/backends can even coexist or run
concurrently in the same worktree without stomping each other's objects.

## Unified FP-contraction policy

`-ffp-contract=off -fno-math-errno` is a **unified policy spanning all four repos**
(`audiolib`, `lib/nr`, `lib/aec`, the `../pipelines/` Makefile): every TU
each Makefile compiles — own sources and vendored NE10 alike — builds
with both flags. The second flag guarantees that guarded AArch64 `sqrtf`
lowers to `FSQRT` without a cold errno fallback; production code does not
read math `errno`.
They are appended LAST in the `CFLAGS` assembly (after
`EXTRA_CFLAGS`, `WERROR`) so nothing can
override it. `EXTRA_CFLAGS` (or a
`CFLAGS=` override) containing `-Ofast`/`-ffast-math`/`-ffp-contract=<any>`
is rejected at parse time:

```
$ make EXTRA_CFLAGS=-ffast-math
Makefile:NNN: *** FP policy conflict: CFLAGS/CXXFLAGS/CPPFLAGS/EXTRA_CFLAGS contains -ffast-math; this repo pins -ffp-contract=off; remove -ffast-math from CFLAGS/CXXFLAGS/CPPFLAGS/EXTRA_CFLAGS.  Stop.
```

`../../audiolib/common/scripts/audit_fp_contract.sh` is the disassembly-level
proof the flag actually bites (audiolib's and NR's TUs —
`../pipelines/`'s own TUs, apart from the ones `pipelines/scripts/audit_fp_contract.sh` lists, are CLI/glue code with no
per-sample math loops of their own). See
`audiolib/common/README.md`'s "FP-contraction policy" section for the full
cross-repo writeup.

[返回本主題](README.md)
