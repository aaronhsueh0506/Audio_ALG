CC  ?= cc
CXX ?= c++
AR  ?= ar
RANLIB ?= ranlib
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
# Same hook/convention as the dfn2 stream Makefile: reaches this directory's own compiles and every sub-make below.
EXTRA_CFLAGS ?=
override CFLAGS += -ffp-contract=off -fno-math-errno -I. -Idfn2 -I../../lib/ainr/dfn2 -I../common $(EXTRA_CFLAGS)
LDFLAGS ?=
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif

include ../../lib/deps.mk

# One archive runs every model (AINR_MODEL_ID_FULL, _LITE, _FULL_L0): cfg->model_id picks it at run time, the lite model
# through DFN2GridSpec.mask_only of dfn2_grids.h. There is no variant knob.
ifneq ($(origin MASK_ONLY),undefined)
$(error MASK_ONLY is gone: one archive runs the full and the mask-only model (DFN2GridSpec.mask_only))
endif

WERROR ?= 0
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif

$(eval $(call RESOLVE_COMMON_LIB))
override CFLAGS += -I$(COMMON_DIR)/include -I$(COMMON_DIR)

$(eval $(call CHECK_01,SIMD))

SIMD_CPPFLAGS :=
ifeq ($(SIMD),0)
SIMD_CPPFLAGS += -DSIMD_KERNELS_FORCE_SCALAR
endif

# Forwarded to the dfn2/ sub-make: same shape as pipelines/Makefile's own FWD / stream/aiaec's FWD.
FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)

BUILD_DIR := build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) LDFLAGS=$(LDFLAGS) SIMD=$(SIMD) SIMD_CPPFLAGS=$(SIMD_CPPFLAGS) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)

# ainr.c resolves cfg->model_id -- it lives here, one level above dfn2/, instead of inside its own build. It only needs
# dfn2/'s headers, never recompiles dfn2's core.
STREAM_SOURCES := ainr.c
STREAM_HEADERS := ainr.h dfn2_grids.h graph_io_dfn2.h dfn2/dfn2_stream.h ../../lib/ainr/dfn2/dfn2_grid.h ../common/graph_io.h ../common/stream_mem.h ../common/stream_run.h
LIB := $(OBJ_DIR)/libainr.a
LIB_OBJECTS := $(OBJ_DIR)/ainr.o
VPATH := . ../common

.PHONY: all lib print-lib-path print-cflags print-sources test dfn2-lib \
	test-ainr-dfn2 test-ainr-freq test-ainr-latency test-ainr-blocks test-ainr-freq-nonfinite \
	test-ainr-state-generation test-ainr-pool-gates test-ainr-atten-lim test-ainr-model-id test-ainr-graph-io \
	test-link-only-ainr work-dumper graph-io-dumper audit-no-stdio clean _cfg_guard

all: lib

lib: $(LIB)

print-lib-path:
	@echo "$(abspath $(LIB))"

print-cflags:
	@printf '%s\n' "$(CFLAGS) $(SIMD_CPPFLAGS)"

print-sources:
	@printf '%s\n' "$(STREAM_SOURCES)"

$(LIB): $(LIB_OBJECTS) | _cfg_guard
	rm -f "$@"
	$(AR) rcs "$@" $(LIB_OBJECTS)

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/%.o: %.c $(STREAM_HEADERS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -MMD -MP -c -o "$@" "$<"

-include $(LIB_OBJECTS:.o=.d)

COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

# dfn2-lib: sub-make dfn2/ for its own archive (same orchestration shape as stream/aiaec's
# deepvqe-lib/ulcnet-lib and pipelines/Makefile's COMMON_LIB/AEC_LIB/NR_LIB resolution), never
# recompiling dfn2's core sources into this directory. DFN2_LIB asks dfn2/ for the archive's path the
# first time a recipe uses it and keeps the answer (not a top-level := shell call, so a plain
# `make clean`/`print-cflags` here never triggers a sub-make).
dfn2-lib:
	+$(MAKE) --no-print-directory -C dfn2 $(FWD) lib

DFN2_LIB = $(eval DFN2_LIB := $$(shell $$(MAKE) -s --no-print-directory -C dfn2 $$(FWD) print-lib-path))$(DFN2_LIB)

# The host-only ainr.h suites (no NPU) link this directory's archive, the dfn2 archive and audiolib; the library reads
# no test flag, so only a suite's own source is built per model.
CORE_HEADERS := ../../lib/ainr/dfn2/dfn2_grid.h \
	../../lib/ainr/dfn2/dfn2_process.h \
	../../lib/ainr/dfn2/dfn2_model_io.h \
	../../lib/ainr/dfn2/dfn2_model_io_priv.h \
	../../lib/ainr/dfn2/dfn2_prepost.h

# The test fixtures and the headers the suites include (ERB file reader, graph rows).
TEST_FIXTURE := tests/ainr_test_fixture.h dfn2/tests/erb_fixture.h ainr_erb_file.h graph_io_dfn2.h \
	../common/graph_io.h ../common/stream_check.h ../common/tests/stream_test_work.h

TEST_DEPS := $(LIB) dfn2-lib $(TEST_FIXTURE) $(CORE_HEADERS) $(STREAM_HEADERS) $(COMMON_LIB) $(COMMON_HEADERS)

# A suite built and run once: $(1) binary, $(2) its source under tests/, $(3) extra compile flags (the configs' model id,
# -DAINR_TEST_MODEL_ID=<AINR_MODEL_ID_*>; the fixture's default is AINR_MODEL_ID_FULL), $(4) extra sources (test-only
# helpers that are in no archive).
define RUN_ONE
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(3) tests/$(2) $(4) "$(LIB)" "$(DFN2_LIB)" "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(1)"
	"$(OBJ_DIR)/$(1)"
endef

# test-ainr-dfn2, test-ainr-freq: ainr.h against dfn2_stream_* driven directly on the full model's real catalog grids.
test-ainr-dfn2: tests/test_ainr_dfn2.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_ONE,test_ainr_dfn2,test_ainr_dfn2.c,,)

test-ainr-freq: tests/test_ainr_freq.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_ONE,test_ainr_freq,test_ainr_freq.c,,)

# The per-model suites run for the full model (the fixture's default) and the lite one.
define RUN_FULL_AND_LITE
$(1): tests/$(2) $(TEST_DEPS) | _cfg_guard
	$$(call RUN_ONE,$(2:.c=)_full,$(2),,)
	$$(call RUN_ONE,$(2:.c=)_lite,$(2),-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_LITE,)
endef
$(eval $(call RUN_FULL_AND_LITE,test-ainr-latency,test_ainr_latency.c))
$(eval $(call RUN_FULL_AND_LITE,test-ainr-freq-nonfinite,test_ainr_freq_nonfinite.c))
$(eval $(call RUN_FULL_AND_LITE,test-ainr-state-generation,test_ainr_state_generation.c))
$(eval $(call RUN_FULL_AND_LITE,test-ainr-pool-gates,test_ainr_pool_gates.c))
$(eval $(call RUN_FULL_AND_LITE,test-ainr-atten-lim,test_ainr_atten_lim.c))

# test-ainr-blocks: the mask_lookahead 0 model (AINR_MODEL_ID_FULL_L0, the configs' model id): the block stream of every
# N > 1 row against the N == 1 stream.
test-ainr-blocks: tests/test_ainr_blocks.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_ONE,test_ainr_blocks,test_ainr_blocks.c,-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_FULL_L0,)

# work-dumper: builds tests/dump_work.c (EXTRA_CFLAGS=-DAINR_TEST_MODEL_ID=<AINR_MODEL_ID_* of ainr.h> for a model other
# than the full one) and prints the binary path. It prints the grid's lookaheads, the graph info status and the
# StreamWork views (counts, shapes, element counts) of one config from real preprocess calls, for the Python pins to
# compare against the exporter.
$(OBJ_DIR)/dump_work: tests/dump_work.c $(TEST_DEPS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/dump_work.c "$(LIB)" "$(DFN2_LIB)" "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$@"

work-dumper: $(OBJ_DIR)/dump_work
	@echo "$(abspath $(OBJ_DIR))/dump_work"

# test-ainr-model-id: cfg->model_id picks the model at run time (tests/test_ainr_model_id.c): NONE and an unknown id are
# refused by every entry before the grid is read; each of the three models resolves its grids (the table's rows sized,
# initialised and given their graph and head count, every other N in 1..64 AINR_ERR_NO_GRAPH, N = 65 refused).
test-ainr-model-id: tests/test_ainr_model_id.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_ONE,test_ainr_model_id,test_ainr_model_id.c,,)

# test-ainr-graph-io: the DFN2 graph rows (graph_io_dfn2.h) against ainr_get_graph_info() of their model and the
# StreamWork of real preprocess calls (tests/test_ainr_graph_io.c), once per model. stream_check_work() links
# ../common/stream_check.c (never in the archive).
test-ainr-graph-io: tests/test_ainr_graph_io.c ../common/stream_check.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_ONE,test_ainr_graph_io_full,test_ainr_graph_io.c,-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_FULL,../common/stream_check.c)
	$(call RUN_ONE,test_ainr_graph_io_full_l0,test_ainr_graph_io.c,-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_FULL_L0,../common/stream_check.c)
	$(call RUN_ONE,test_ainr_graph_io_lite,test_ainr_graph_io.c,-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_LITE,../common/stream_check.c)

# graph-io-dumper: tests/dump_graph_io.c prints the rows of graph_io_dfn2.h and the tables' layout constants;
# the Python pin AINR/tests/test_dfn2_port_order.py compares them with a fresh export. Prints the binary path.
$(OBJ_DIR)/dump_graph_io: tests/dump_graph_io.c graph_io_dfn2.h ../common/graph_io.h ../common/stream_run.h | _cfg_guard
	$(CC) $(CFLAGS) tests/dump_graph_io.c -lm -o "$@"

graph-io-dumper: $(OBJ_DIR)/dump_graph_io
	@echo "$(abspath $(OBJ_DIR))/dump_graph_io"

# test-link-only-ainr: links tests/link_only_ainr.c -- which #includes ONLY ainr.h -- against the built libainr.a and
# libdfn2_stream.a, once for the full model and once for the lite one (-DAINR_TEST_EXPECT_LITE); both complete a real
# round trip from the one archive, which exports ainr_* and no checker.
AINR_SYMBOLS := ainr_get_mem_size ainr_get_graph_info ainr_init ainr_get_mem_size_freq ainr_init_freq

test-link-only-ainr: tests/link_only_ainr.c $(LIB) dfn2-lib
	@for model in "full:" "lite:-DAINR_TEST_EXPECT_LITE"; do \
	  tag="$${model%%:*}"; def="$${model#*:}"; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $$def tests/link_only_ainr.c "$(LIB)" "$(DFN2_LIB)" "$(COMMON_LIB)" -lm \
	     -o "$(OBJ_DIR)/link_only_ainr_$$tag" || exit 1; \
	  "$(OBJ_DIR)/link_only_ainr_$$tag" || exit 1; \
	done; \
	for sym in $(AINR_SYMBOLS); do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	if nm "$(LIB)" 2>/dev/null | grep -Eq " [Tt] _?stream_check_(ports|work)$$"; then \
	  echo "FAIL: $(LIB) carries the debug checker (libstream_check.a)" >&2; exit 1; fi; \
	echo "test-link-only-ainr: PASS (the archive exports ainr_* and runs both models as documented)"

test: test-ainr-dfn2 test-ainr-freq test-ainr-latency test-ainr-blocks test-ainr-freq-nonfinite \
	test-ainr-state-generation test-ainr-pool-gates test-ainr-atten-lim test-ainr-model-id test-ainr-graph-io test-link-only-ainr

# audit-no-stdio: $(LIB) has no undefined stdio reference; recipe in lib/deps.mk.
audit-no-stdio: $(LIB)
	$(AUDIT_NO_STDIO_RECIPE)

clean:
	rm -rf "$(BUILD_DIR)"
	+$(MAKE) --no-print-directory -C dfn2 clean
