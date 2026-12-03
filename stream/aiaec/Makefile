CC  ?= cc
CXX ?= c++
AR  ?= ar
RANLIB ?= ranlib
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
# Same hook/convention as the per-model stream Makefiles (deepvqe_s, ulcnet): reaches this
# directory's own compiles and every sub-make below.
EXTRA_CFLAGS ?=
override CFLAGS += -ffp-contract=off -fno-math-errno -I. -Ideepvqe_s -I../../lib/aiaec/deepvqe_s -Iulcnet -I../../lib/aiaec/ulcnet -I../common $(EXTRA_CFLAGS)
LDFLAGS ?=
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif

include ../../lib/deps.mk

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

# Forwarded to every child model directory's Makefile (deepvqe_s, ulcnet): same shape as
# pipelines/Makefile's own FWD, scoped to what those Makefiles actually accept.
FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)

BUILD_DIR := build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) LDFLAGS=$(LDFLAGS) SIMD=$(SIMD) SIMD_CPPFLAGS=$(SIMD_CPPFLAGS) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)

# aiaec.c dispatches across both model directories (DeepVQE-S and Align-ULCNet) by cfg->model_id -- it lives here,
# one level above both, instead of inside either one's own build. It only needs their headers, never their core
# sources: no CORE_SOURCES in this Makefile.
STREAM_SOURCES := aiaec.c
STREAM_HEADERS := aiaec.h aiaec_internal.h deepvqe_s/deepvqe_stream.h ../../lib/aiaec/deepvqe_s/deepvqe_prepost.h \
	ulcnet/ulcnet_stream.h ../../lib/aiaec/ulcnet/ulcnet_prepost.h \
	../../lib/aiaec/ulcnet/ulcnet_model_io.h graph_io_deepvqes.h graph_io_alignulcnet.h \
	../common/graph_io.h ../common/stream_mem.h ../common/stream_run.h

LIB := $(OBJ_DIR)/libaiaec.a
LIB_OBJECTS := $(OBJ_DIR)/aiaec.o
VPATH := .

.PHONY: all lib print-lib-path print-cflags print-sources test deepvqe-lib ulcnet-lib \
	test-aiaec-catalog test-aiaec-block test-aiaec-freq test-aiaec-nonfinite test-aiaec-model-id test-aiaec-packet test-aiaec-graph-io link-only-aiaec \
	bind-dumpers graph-io-dumper packet-driver audit-no-stdio clean _cfg_guard

all: lib

lib: $(LIB)

print-lib-path:
	@echo "$(abspath $(LIB))"

print-cflags:
	@printf '%s\n' "$(CFLAGS) $(SIMD_CPPFLAGS)"

print-sources:
	@printf '%s\n' "$(STREAM_SOURCES)"

$(LIB): $(LIB_OBJECTS)
	rm -f "$@" && $(AR) rcs "$@" $(LIB_OBJECTS)

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/%.o: %.c $(STREAM_HEADERS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -MMD -MP -c -o "$@" "$<"

-include $(LIB_OBJECTS:.o=.d)

COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

# deepvqe-lib/ulcnet-lib: sub-make each model directory for its own archive, same orchestration
# shape as pipelines/Makefile's COMMON_LIB/AEC_LIB/NR_LIB resolution (print-lib-path then lib),
# never recompiling a model's core sources into this directory. aiaec.o references both models' streams.
# Resolved lazily inside recipes (never as a top-level := shell call) so a plain
# `make clean`/`print-cflags` here does not trigger a full sub-build, same reasoning as
# lib/deps.mk's RESOLVE_COMMON_LIB skipping itself for clean.
deepvqe-lib:
	+$(MAKE) --no-print-directory -C deepvqe_s $(FWD) lib

ulcnet-lib:
	+$(MAKE) --no-print-directory -C ulcnet $(FWD) lib

# Model cores and streams that any binary compiling aiaec.c from source needs: aiaec.c references
# both models' streams, exactly like linking libaiaec.a does.
DEEPVQE_CORE_SOURCES := ../../lib/aiaec/deepvqe_s/deepvqe_process.c \
	../../lib/aiaec/deepvqe_s/deepvqe_prepost.c
DEEPVQE_CORE_HEADERS := ../../lib/aiaec/deepvqe_s/deepvqe_process.h \
	../../lib/aiaec/deepvqe_s/deepvqe_prepost.h
ULCNET_CORE_SOURCES := ../../lib/aiaec/ulcnet/ulcnet_model_io.c \
	../../lib/aiaec/ulcnet/ulcnet_prepost.c
ULCNET_CORE_HEADERS := ../../lib/aiaec/ulcnet/ulcnet_model_io.h \
	../../lib/aiaec/ulcnet/ulcnet_prepost.h
ULCNET_STREAM_SOURCES := ulcnet/ulcnet_stream.c
ULCNET_STREAM_HEADERS := ulcnet/ulcnet_stream.h

TEST_SOURCES := $(DEEPVQE_CORE_SOURCES) deepvqe_s/deepvqe_stream.c \
	$(ULCNET_CORE_SOURCES) $(ULCNET_STREAM_SOURCES) aiaec.c
TEST_DEPS := $(DEEPVQE_CORE_HEADERS) $(ULCNET_CORE_HEADERS) $(ULCNET_STREAM_HEADERS) \
	$(STREAM_HEADERS) $(wildcard tests/*.h) ../common/tests/stream_test_work.h $(COMMON_LIB) $(COMMON_HEADERS)

# The per-model test sources are built once per model with -DAIAEC_TEST_MODEL_ID=<AIAEC_MODEL_ID_* of aiaec.h>, the model
# id their configs carry (a test fixture: the library itself takes the id from cfg->model_id at run time).
MODELS := deepvqe_s=AIAEC_MODEL_ID_E2E align_ulcnet=AIAEC_MODEL_ID_HYBRID

# One test source built and run once per model. $(1) test name, $(2) extra compile flags, $(3) extra sources.
define RUN_PER_MODEL
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec##*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(2) -DAIAEC_TEST_MODEL_ID=$$id \
	    tests/$(1).c $(TEST_SOURCES) $(3) "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(1)_$$tag"; \
	  "$(OBJ_DIR)/$(1)_$$tag"; \
	done
endef

# test_aiaec_catalog: refusal order, the N values with no graph row (accepted by the library), and the registered
# rows (both models: 16k/256 N=1, 16k/512 N=1 and N=4, 48k/1024 N=1 and N=2).
test-aiaec-catalog: $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_catalog,)

# test_aiaec_block: the block entry end to end against deepvqe_stream_*/ulcnet_stream_* driven
# directly.
test-aiaec-block: $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_block,)

# test_aiaec_freq: the _freq family against the PCM block family and an external AcStft/AcIstft, the tail
# drain, pool sizes.
test-aiaec-freq: $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_freq,)

# test_aiaec_nonfinite: +-FLT_MAX is finite input (every feature tensor stays finite), NaN/Inf in any input plane is
# refused with AIAEC_ERR_NONFINITE_INPUT before any state change; per model.
test-aiaec-nonfinite: $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_nonfinite,)

# test_aiaec_packet: Align-ULCNet's packet graph (16k/512 N=4, layout 19) against a host accelerator that implements the
# graph's frame_reset semantics; the hybrid model only.
test-aiaec-packet: $(TEST_DEPS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) \
	  tests/test_aiaec_packet.c $(TEST_SOURCES) "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/test_aiaec_packet"
	"$(OBJ_DIR)/test_aiaec_packet"

# test_aiaec_model_id: cfg->model_id selects the model at run time in one build: NONE and an unknown id are refused by
# every entry before the grid is read, both models resolve the same {sr, fft, hop_in} to their own rows and pool sizes.
test-aiaec-model-id: $(TEST_DEPS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/test_aiaec_model_id.c $(TEST_SOURCES) "$(COMMON_LIB)" $(LDFLAGS) -lm \
	  -o "$(OBJ_DIR)/test_aiaec_model_id"
	"$(OBJ_DIR)/test_aiaec_model_id"

# test-aiaec-graph-io: the graph rows (graph_io_deepvqes.h, graph_io_alignulcnet.h) against aiaec_get_graph_info() and
# the StreamWork of real pre calls, per model; stream_check_work() links ../common/stream_check.c (never in the archive).
test-aiaec-graph-io: $(TEST_DEPS) tests/test_aiaec_graph_io.c graph_io_deepvqes.h graph_io_alignulcnet.h ../common/graph_io.h | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_graph_io,,../common/stream_check.c)

# graph-io-dumper: tests/dump_graph_io.c prints the rows of both graph tables and their layout constants;
# AIAEC/tests/test_aiaec_bind_info_pin.py compares them with a fresh export. Prints the binary path.
$(OBJ_DIR)/dump_graph_io: tests/dump_graph_io.c graph_io_deepvqes.h graph_io_alignulcnet.h ../common/graph_io.h ../common/stream_run.h | _cfg_guard
	$(CC) $(CFLAGS) tests/dump_graph_io.c -lm -o "$@"

graph-io-dumper: $(OBJ_DIR)/dump_graph_io
	@echo "$(abspath $(OBJ_DIR))/dump_graph_io"

# bind-dumpers: builds tests/dump_bind_info.c once per model and prints the
# two binary paths (deepvqe_s first). AIAEC/tests/test_aiaec_bind_info_pin.py runs them and compares
# the StreamWork signal and head views of a real pre call with the ONNX export.
bind-dumpers: $(TEST_DEPS) | _cfg_guard
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec##*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -DAIAEC_TEST_MODEL_ID=$$id \
	    tests/dump_bind_info.c $(TEST_SOURCES) "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/dump_bind_info_$$tag"; \
	done
	@echo "$(abspath $(OBJ_DIR))/dump_bind_info_deepvqe_s"
	@echo "$(abspath $(OBJ_DIR))/dump_bind_info_align_ulcnet"

# packet-driver: tests/packet_driver.c (the hybrid model's _freq family behind a binary stdin/stdout protocol, N chosen
# per request); prints the binary path for AIAEC/tests/test_aiaec_packet_ort.py.
packet-driver: $(TEST_DEPS) | _cfg_guard
	@$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) \
	  tests/packet_driver.c $(TEST_SOURCES) "$(COMMON_LIB)" $(LDFLAGS) -lm -o "$(OBJ_DIR)/packet_driver"
	@echo "$(abspath $(OBJ_DIR))/packet_driver"

# link_only_aiaec: only #includes aiaec.h and links against the already-built libaiaec.a +
# deepvqe_s's own libdeepvqe_stream.a + ulcnet's own libulcnet_stream.a (not recompiling any of
# their sources) -- confirms the shipped archives actually export the customer entry points, that both models
# construct from the one archive and that deepvqe_stream_*/ulcnet_stream_* are unaffected, same spirit as
# stream/ainr/dfn2's link_only_ainr.c.
LINK_ONLY_AIAEC_BIN := $(OBJ_DIR)/link_only_aiaec

# Struct-taking entries aiaec.h exports.
AIAEC_STRUCT_SYMS := aiaec_get_mem_size aiaec_get_graph_info aiaec_init aiaec_preprocess \
	aiaec_get_mem_size_freq aiaec_init_freq aiaec_preprocess_freq

$(LINK_ONLY_AIAEC_BIN): tests/link_only_aiaec.c aiaec.h $(LIB) deepvqe-lib ulcnet-lib $(COMMON_LIB) | _cfg_guard
	@dv="$$($(MAKE) -s --no-print-directory -C deepvqe_s $(FWD) print-lib-path)"; \
	ul="$$($(MAKE) -s --no-print-directory -C ulcnet $(FWD) print-lib-path)"; \
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/link_only_aiaec.c "$(LIB)" "$$dv" "$$ul" "$(COMMON_LIB)" \
		$(LDFLAGS) -lm -o "$@"

link-only-aiaec: $(LINK_ONLY_AIAEC_BIN)
	"$(LINK_ONLY_AIAEC_BIN)"
	@dv="$$($(MAKE) -s --no-print-directory -C deepvqe_s $(FWD) print-lib-path)"; \
	ul="$$($(MAKE) -s --no-print-directory -C ulcnet $(FWD) print-lib-path)"; \
	for sym in $(AIAEC_STRUCT_SYMS); do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	for sym in aiaec_status_text aiaec_postprocess aiaec_postprocess_freq; do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	if nm "$(LIB)" 2>/dev/null | grep -Eq 'stream_check_(ports|work)'; then \
	  echo "FAIL: $(LIB) carries the debug checker (libstream_check.a)" >&2; exit 1; \
	fi; \
	nm "$$dv" 2>/dev/null | grep -Eq ' T _?deepvqe_stream_post_process_freq$$' || { echo "FAIL: deepvqe_stream_post_process_freq not exported by $$dv" >&2; exit 1; }; \
	for sym in ulcnet_stream_pre_process_f32 ulcnet_stream_pre_process_freq ulcnet_stream_pre_process_packet_f32 ulcnet_stream_pre_process_packet_freq ulcnet_stream_get_mem_size ulcnet_prepost_views ulcnet_prepost_init ulcnet_model_io_pre_frame ulcnet_model_io_views ulcnet_model_io_descriptor_validate; do \
	  nm "$$ul" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $$ul" >&2; exit 1; }; \
	done; \
	nm "$$dv" 2>/dev/null | grep -Eq ' T _?deepvqe_stream_init$$' || { echo "FAIL: deepvqe_stream_init not exported by $$dv" >&2; exit 1; }; \
	nm "$$ul" 2>/dev/null | grep -Eq ' T _?ulcnet_stream_init$$' || { echo "FAIL: ulcnet_stream_init not exported by $$ul" >&2; exit 1; }; \
	echo "link-only-aiaec: PASS ($(LIB) exports aiaec_*, $$dv exports deepvqe_stream_*, $$ul exports ulcnet_stream_*)"

test: test-aiaec-catalog test-aiaec-block test-aiaec-freq test-aiaec-nonfinite test-aiaec-model-id test-aiaec-packet test-aiaec-graph-io link-only-aiaec

# audit-no-stdio: $(LIB) has no undefined stdio reference; recipe in lib/deps.mk (MASK_ONLY does not exist here).
audit-no-stdio: MASK_ONLY := n/a
audit-no-stdio: $(LIB)
	$(AUDIT_NO_STDIO_RECIPE)

clean:
	rm -rf "$(BUILD_DIR)"
	+$(MAKE) --no-print-directory -C deepvqe_s clean
	+$(MAKE) --no-print-directory -C ulcnet clean
	+$(MAKE) --no-print-directory -C front clean
