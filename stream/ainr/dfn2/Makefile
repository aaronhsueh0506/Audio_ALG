CC  ?= cc
CXX ?= c++
AR  ?= ar
RANLIB ?= ranlib
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
# EXTRA_CFLAGS is the supported hook for a caller's own flags (e.g. a cross-compile -arch/--target):
# it reaches both this directory's own compiles and the audiolib sub-make below (as that
# Makefile's own EXTRA_CFLAGS), same convention as pipelines/Makefile's FWD. Plain CFLAGS is never
# forwarded to the sub-make -- audiolib's Makefile treats a command-line CFLAGS override as fatal
# (it would silently drop that Makefile's own FP-contraction policy and NE10 defines), and this
# directory's own CFLAGS carries -I paths meaningless there.
EXTRA_CFLAGS ?=
# Same floating-point/include invariants as AINR/Makefile.
override CFLAGS += -ffp-contract=off -fno-math-errno -I. -I../../../lib/ainr/dfn2 -I../../common $(EXTRA_CFLAGS)
LDFLAGS ?=
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif

include ../../../lib/deps.mk

# One archive runs the full and the mask-only model: DFN2GridSpec.mask_only picks the model at run time, so there is no
# variant knob here (a -DDFN2_MASK_ONLY build is refused by dfn2_grid.h). The tests take the grid's model from
# -DDFN2_TEST_MASK_ONLY (0 / 1) and run once per model.
ifneq ($(origin MASK_ONLY),undefined)
$(error MASK_ONLY is gone: one archive runs the full and the mask-only model (DFN2GridSpec.mask_only))
endif

WERROR ?= 0
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif

# RESOLVE_COMMON_LIB (from lib/deps.mk) resolves COMMON_LIB via a sub-make forwarding
# BACKEND/SIMD/TOOLCHAIN_FWD and validates it -- a cross-compile (different CC/CXX, or
# EXTRA_CFLAGS carrying e.g. -arch arm64e) must build a COMMON_LIB for the SAME target, not
# silently fall back to the host default and fail to link only once an external consumer tries to
# use it; exercised by hand with a cross CC (e.g. CC=clang EXTRA_CFLAGS="-arch arm64e"), no local
# test here since it needs an actual alternate toolchain available. Skipped outright (not just the
# validation) for a plain `make clean` -- see RESOLVE_COMMON_LIB's own comment.
$(eval $(call RESOLVE_COMMON_LIB))
override CFLAGS += -I$(COMMON_DIR)/include -I$(COMMON_DIR)

$(eval $(call CHECK_01,SIMD))

SIMD_CPPFLAGS :=
ifeq ($(SIMD),0)
SIMD_CPPFLAGS += -DSIMD_KERNELS_FORCE_SCALAR
endif

BUILD_DIR := build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) LDFLAGS=$(LDFLAGS) SIMD=$(SIMD) SIMD_CPPFLAGS=$(SIMD_CPPFLAGS) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)

# The DFN2 core, recompiled here under this OBJ_DIR (the lib/ainr/dfn2 archive AINR/Makefile builds is the same
# source set; a stream build keeps objects of its own, never sharing an object directory).
CORE_SOURCES := ../../../lib/ainr/dfn2/dfn2_process.c \
	../../../lib/ainr/dfn2/dfn2_model_io.c \
	../../../lib/ainr/dfn2/dfn2_prepost.c
CORE_HEADERS := ../../../lib/ainr/dfn2/dfn2_grid.h \
	../../../lib/ainr/dfn2/dfn2_process.h \
	../../../lib/ainr/dfn2/dfn2_model_io.h \
	../../../lib/ainr/dfn2/dfn2_model_io_priv.h \
	../../../lib/ainr/dfn2/dfn2_prepost.h

STREAM_SOURCES := dfn2_stream.c
STREAM_HEADERS := dfn2_stream.h ../../common/stream_mem.h ../../common/stream_run.h
TEST_HEADERS := tests/erb_fixture.h

LIB := $(OBJ_DIR)/libdfn2_stream.a
LIB_OBJECTS := $(OBJ_DIR)/dfn2_process.o $(OBJ_DIR)/dfn2_model_io.o $(OBJ_DIR)/dfn2_prepost.o \
	$(OBJ_DIR)/dfn2_stream.o

VPATH := ../../../lib/ainr/dfn2

COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

# The host tests link the archive (the library reads no test flag; only a test's main is built per model).
TEST_DEPS := $(LIB) $(CORE_HEADERS) $(STREAM_HEADERS) $(TEST_HEADERS) $(COMMON_LIB) $(COMMON_HEADERS)

.PHONY: all lib print-lib-path print-cflags print-sources test smoke check-erb-file verify-vs-sample fail-table pool-size \
	freq-only freq-rows packet-equiv lifecycle lookahead-blocks erb-partition test-both-models check-header-cxx \
	audit-no-stdio clean _cfg_guard

all: lib

lib: $(LIB)

print-lib-path:
	@echo "$(abspath $(LIB))"

print-cflags:
	@printf '%s\n' "$(CFLAGS) $(SIMD_CPPFLAGS)"

print-sources:
	@printf '%s\n' "$(CORE_SOURCES) $(STREAM_SOURCES)"

$(LIB): $(LIB_OBJECTS)
	rm -f "$@" && $(AR) rcs "$@" $(LIB_OBJECTS)

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/%.o: %.c $(CORE_HEADERS) $(STREAM_HEADERS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -MMD -MP -c -o "$@" "$<"

-include $(LIB_OBJECTS:.o=.d)

# A host test built against the archive and run once per model: $(1) target, $(2) its source under tests/, $(3) extra
# dependencies, $(4) extra arguments of a second run (empty: one run). -DDFN2_TEST_MASK_ONLY=1 is the mask-only model's
# grids.
define RUN_BOTH_MODELS
$(1): tests/$(2) $(TEST_DEPS) $(3) | _cfg_guard
	@set -e; for m in 0 1; do \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -DDFN2_TEST_MASK_ONLY=$$$$m tests/$(2) "$(LIB)" "$(COMMON_LIB)" $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/$(1)_m$$$$m"; \
	  "$(OBJ_DIR)/$(1)_m$$$$m"; \
	  if [ -n "$(4)" ]; then "$(OBJ_DIR)/$(1)_m$$$$m" $(4); fi; \
	done
endef

$(eval $(call RUN_BOTH_MODELS,smoke,smoke_dfn2_stream.c,,))
# The sample-side ERB file reader (../ainr_erb_file.h) against dfn2_stream_init.
$(eval $(call RUN_BOTH_MODELS,check-erb-file,check_erb_file.c,../ainr_erb_file.h,))
# dfn2_stream against an independent re-implementation of the board sample's own loop, built directly against
# lib/ainr/dfn2 + audiolib (never against dfn2_stream.c's internals); --inject-shift proves the comparison can fail.
$(eval $(call RUN_BOTH_MODELS,verify-vs-sample,verify_vs_sample.c,,--inject-shift))
# Run-status table of dfn2_stream_post_process() against a stand-in accelerator that keeps its own state.
$(eval $(call RUN_BOTH_MODELS,fail-table,fail_table.c,,))
$(eval $(call RUN_BOTH_MODELS,pool-size,pool_size.c,,))
# The freq_only context against a full one.
$(eval $(call RUN_BOTH_MODELS,freq-only,freq_only.c,,))
# The spectrum entries: latency matrix, stale-pool gate, refusals, warm-up and generation.
$(eval $(call RUN_BOTH_MODELS,freq-rows,freq_rows.c,,))
# The packet entries (N > 1) against N one-frame hops of the same stand-in accelerator.
$(eval $(call RUN_BOTH_MODELS,packet-equiv,packet_equiv.c,,))
# The call lifecycle (gates, refused runs per tensor, generation table, warm-up) on a freq_only context.
$(eval $(call RUN_BOTH_MODELS,lifecycle,lifecycle.c,,))
# Blocks of N > 1 frames on a mask_lookahead > 0 grid against a one-frame reference of the same stand-in accelerator.
$(eval $(call RUN_BOTH_MODELS,lookahead-blocks,lookahead_blocks.c,,))
# The inverse ERB table check (partition of unity); with arguments, an fb_*.bin through the loader.
$(eval $(call RUN_BOTH_MODELS,erb-partition,erb_partition.c,,))

test: smoke check-erb-file verify-vs-sample fail-table pool-size freq-only freq-rows packet-equiv lifecycle lookahead-blocks erb-partition test-both-models check-header-cxx

# check-header-cxx: a C++ consumer of the DFN2 headers (tests/cxx_consumer.cpp) must reference no mangled symbol;
# a generated probe calling one C++-linkage function must show one, so the scan is shown able to fail.
CXX_PROBE_FLAGS = -std=c++11 -Wall -Wextra -Werror $(filter -I% -D%,$(CFLAGS))
check-header-cxx: tests/cxx_consumer.cpp $(CORE_HEADERS) $(STREAM_HEADERS)
	@mkdir -p "$(OBJ_DIR)"
	$(CXX) $(CXX_PROBE_FLAGS) -c tests/cxx_consumer.cpp -o "$(OBJ_DIR)/cxx_consumer.o"
	@printf 'int dfn2_cxx_control(int v);\nint dfn2_cxx_probe(int v) { return dfn2_cxx_control(v); }\n' > "$(OBJ_DIR)/cxx_control.cpp"
	$(CXX) $(CXX_PROBE_FLAGS) -c "$(OBJ_DIR)/cxx_control.cpp" -o "$(OBJ_DIR)/cxx_consumer_control.o"
	@mangled="$$(nm -u "$(OBJ_DIR)/cxx_consumer.o" | grep -E '(^|[ ])_?_Z' || true)"; \
	if [ -n "$$mangled" ]; then echo "FAIL: C++ linkage leaked from the DFN2 headers:" >&2; echo "$$mangled" >&2; exit 1; fi; \
	nm -u "$(OBJ_DIR)/cxx_consumer.o" | grep -Eq '(^|[ ])_?dfn2_state_mem_size$$' || { echo "FAIL: dfn2_state_mem_size not referenced with C linkage" >&2; exit 1; }; \
	nm -u "$(OBJ_DIR)/cxx_consumer_control.o" | grep -Eq '(^|[ ])_?_Z[0-9]+dfn2_cxx_control' || { echo "FAIL: positive control shows no mangled reference" >&2; exit 1; }; \
	echo "check-header-cxx: PASS (every DFN2 call from C++ has C linkage)"

# test-both-models: an external consumer (tests/models_consumer.c, which sees only dfn2_stream.h and the archive, never
# the SDK's own .c files) runs the full and the mask-only model from the one prebuilt libdfn2_stream.a in one program;
# the archive exports the one set of dfn2_stream_* entries, no variant-suffixed name and no variant link symbol.
test-both-models: tests/models_consumer.c $(TEST_DEPS)
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/models_consumer.c "$(LIB)" "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/models_consumer"
	"$(OBJ_DIR)/models_consumer"
	@for sym in dfn2_stream_pre_process dfn2_stream_post_process dfn2_stream_pre_process_freq_dual dfn2_stream_post_process_freq; do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$${sym}$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	if nm "$(LIB)" 2>/dev/null | grep -Eq '_mask_only$$|dfn2_variant_'; then \
	  echo "FAIL: $(LIB) exports a variant-suffixed entry or a variant link symbol" >&2; exit 1; fi; \
	echo "test-both-models: PASS (one archive, both models, one set of entries)"

# audit-no-stdio: $(LIB) has no undefined stdio reference; recipe in lib/deps.mk.
audit-no-stdio: $(LIB)
	$(AUDIT_NO_STDIO_RECIPE)

clean:
	rm -rf "$(BUILD_DIR)"
