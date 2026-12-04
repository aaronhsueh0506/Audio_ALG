# ainr.h over the DFN2 model stream (dfn2/): one archive runs every model (AINR_MODEL_ID_FULL, _LITE, _FULL_L0);
# cfg->model_id picks it at run time, the lite model through DFN2GridSpec.mask_only of dfn2_grids.h. ainr.c lives here,
# one level above dfn2/, and only needs dfn2/'s headers, never a recompile of its core.
STREAM_ROOT := ..
LIB_NAME := libainr.a
SOURCES := ainr.c
HEADERS := ainr.h dfn2_grids.h graph_io_dfn2.h dfn2/dfn2_stream.h ../../lib/ainr/dfn2/dfn2_grid.h ../common/graph_io.h \
	../common/stream_mem.h ../common/stream_run.h
STREAM_INCLUDES := -Idfn2 -I../../lib/ainr/dfn2 -I../common -I../common/tests
# The per-model suites build once per entry of MODELS (-DAINR_TEST_MODEL_ID=<AINR_MODEL_ID_*>); a suite that runs other
# models sets its own MODELS.
MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE full_l0=AINR_MODEL_ID_FULL_L0
MODEL_DEFINE := AINR_TEST_MODEL_ID

# The suites link this archive, the dfn2 archive and audiolib; DFN2_LIB asks dfn2/ for its archive's path the first time
# a recipe uses it (a plain `make clean` never runs a sub-make).
TEST_LIBS = "$(LIB)" "$(DFN2_LIB)" "$(COMMON_LIB)"

include $(STREAM_ROOT)/common/stream.mk

# Forwarded to the dfn2/ sub-make: same shape as pipelines/Makefile's own FWD.
FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)

.PHONY: test dfn2-lib work-dumper graph-io-dumper \
	test-model-id test-graph-io test-block test-batching test-freq test-nonfinite \
	test-pool-gates test-state-generation test-latency test-atten-lim

dfn2-lib:
	+$(MAKE) --no-print-directory -C dfn2 $(FWD) lib

DFN2_LIB = $(eval DFN2_LIB := $$(shell $$(MAKE) -s --no-print-directory -C dfn2 $$(FWD) print-lib-path))$(DFN2_LIB)

# The test fixtures and the headers the suites include (ERB file reader, graph rows).
TEST_DEPS := $(LIB) dfn2-lib $(wildcard tests/*.h) dfn2/tests/erb_fixture.h ainr_erb_file.h graph_io_dfn2.h \
	../common/graph_io.h ../common/stream_check.h ../common/tests/stream_test.h ../common/tests/stream_test_work.h \
	$(COMMON_LIB) $(COMMON_HEADERS)

# model_id: cfg->model_id picks the model at run time: 0 and an unknown id are refused by every entry before the grid is
# read; each model resolves its grids (the table's rows sized, initialised and given their graph and head count, every
# other N in 1..64 AINR_ERR_NO_GRAPH, N = 65 refused).
test-model-id: MODELS := full=AINR_MODEL_ID_FULL
test-model-id: tests/test_ainr_model_id.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_model_id,,,)

# graph_io: the DFN2 graph rows (graph_io_dfn2.h) against ainr_get_graph_info() of their model and the StreamWork of real
# preprocess calls, once per model. stream_check_work() links ../common/stream_check.c (never in the archive).
test-graph-io: tests/test_ainr_graph_io.c ../common/stream_check.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_graph_io,,../common/stream_check.c,)

# block: ainr.h against dfn2_stream_* driven directly on the full model's real grid-table rows.
test-block: MODELS := full=AINR_MODEL_ID_FULL
test-block: tests/test_ainr_block.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_block,,,)

# batching: the mask_lookahead 0 model's block stream of every N > 1 row against the N == 1 stream.
test-batching: MODELS := full_l0=AINR_MODEL_ID_FULL_L0
test-batching: tests/test_ainr_batching.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_batching,,,)

# The _freq family against the PCM family around an external AcStft / AcIstft; N > 1 packet ordering.
test-freq: MODELS := full=AINR_MODEL_ID_FULL
test-freq: tests/test_ainr_freq.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_freq,,,)

# NaN / Inf / over-limit input refused before any state change; the accepted limits.
test-nonfinite: MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE
test-nonfinite: tests/test_ainr_nonfinite.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_nonfinite,,,)

# Short and misaligned pools refused, ERB table refusals, pool sizes pinned.
test-pool-gates: MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE
test-pool-gates: tests/test_ainr_pool_gates.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_pool_gates,,,)

# The state generation: 1 after init, its steps on reset and on every run status.
test-state-generation: MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE
test-state-generation: tests/test_ainr_state_generation.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_state_generation,,,)

# The output trails the input by the model's latency, every N, and a pulse comes back that much later.
test-latency: MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE
test-latency: tests/test_ainr_latency.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_latency,,,)

# ainr_set_atten_lim*(): the limit reaches the enhance stage, survives a reset, and its refusals.
test-atten-lim: MODELS := full=AINR_MODEL_ID_FULL lite=AINR_MODEL_ID_LITE
test-atten-lim: tests/test_ainr_atten_lim.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_ainr_atten_lim,,,)

# work-dumper: builds tests/dump_work.c once per model of MODELS and prints the binaries' paths, one per line in MODELS
# order. Each prints, for one {sr, fft, hop_in} of its model, the status, the grid's lookaheads and the StreamWork views
# of the first block with a job (grammar in the file), for the Python pins to compare against the exporter.
work-dumper: tests/dump_work.c $(TEST_DEPS) | _cfg_guard
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec#*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -D$(MODEL_DEFINE)=$$id tests/dump_work.c $(TEST_LIBS) $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/dump_work_$$tag"; \
	  echo "$(abspath $(OBJ_DIR))/dump_work_$$tag"; \
	done

# graph-io-dumper: tests/dump_graph_io.c prints the rows of graph_io_dfn2.h and the tables' layout constants; the Python
# pin AINR/tests/test_dfn2_port_order.py compares them with a fresh export. Prints the binary path.
$(OBJ_DIR)/dump_graph_io: tests/dump_graph_io.c graph_io_dfn2.h ../common/graph_io.h ../common/stream_run.h | _cfg_guard
	$(CC) $(CFLAGS) tests/dump_graph_io.c -lm -o "$@"

graph-io-dumper: $(OBJ_DIR)/dump_graph_io
	@echo "$(abspath $(OBJ_DIR))/dump_graph_io"

test: test-model-id test-graph-io test-block test-batching test-freq test-nonfinite \
	test-pool-gates test-state-generation test-latency test-atten-lim

clean::
	+$(MAKE) --no-print-directory -C dfn2 clean
