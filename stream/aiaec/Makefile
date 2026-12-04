# AIAEC product archive libaiaec.a: aiaec.c over the model archives of deepvqe_s/ and ulcnet/, which each carry their
# own library core. The tests link the three archives; a customer links them merged (stream/Makefile).
# `make test` runs every test-<job> below, each per model (MODELS) unless it names one.
STREAM_ROOT := ..
LIB_NAME := libaiaec.a
SOURCES := aiaec.c
LIB_DIRS := ../../lib/aiaec/deepvqe_s ../../lib/aiaec/ulcnet
HEADERS := aiaec.h aiaec_internal.h graph_io_deepvqe.h graph_io_ulcnet.h \
	$(wildcard deepvqe_s/*.h ulcnet/*.h $(addsuffix /*.h,$(LIB_DIRS))) \
	$(STREAM_ROOT)/common/graph_io.h $(STREAM_ROOT)/common/stream_mem.h $(STREAM_ROOT)/common/stream_run.h
STREAM_INCLUDES := -Ideepvqe_s -Iulcnet $(addprefix -I,$(LIB_DIRS)) -I$(STREAM_ROOT)/common -I$(STREAM_ROOT)/common/tests
MODELS := deepvqe_s=AIAEC_MODEL_ID_E2E align_ulcnet=AIAEC_MODEL_ID_HYBRID
MODEL_DEFINE := AIAEC_TEST_MODEL_ID

include $(STREAM_ROOT)/common/stream.mk

# Forwarded to the model directories' Makefiles.
FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)

# The model archives, built before a test links them. PART_LIBS is read inside recipes, after `part-libs` has run.
PART_LIBS = $(shell for d in deepvqe_s ulcnet; do $(MAKE) -s --no-print-directory -C $$d $(FWD) print-lib-path; done)
TEST_LIBS = "$(LIB)" $(addprefix ",$(addsuffix ",$(PART_LIBS))) "$(COMMON_LIB)"

.PHONY: test part-libs test-model-id test-graph-io test-block test-batching test-freq test-nonfinite test-pool-gates \
	test-state-generation test-latency test-packet work-dumper graph-io-dumper packet-driver

part-libs:
	+@for d in deepvqe_s ulcnet; do $(MAKE) --no-print-directory -C $$d $(FWD) lib >/dev/null || exit 1; done

TEST_DEPS := $(LIB) part-libs $(COMMON_LIB) $(COMMON_HEADERS) $(wildcard tests/*.h) $(STREAM_ROOT)/common/tests/stream_test.h

# Every model id refused by every entry, each model's rows: refusal order, the delivered grids, its own block.
test-model-id: $(TEST_DEPS) tests/test_aiaec_model_id.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_model_id,,,)

# The graph rows against aiaec_get_graph_info() and the StreamWork of real pre calls; stream_check_work() links
# ../common/stream_check.c (never in the archive).
test-graph-io: $(TEST_DEPS) tests/test_aiaec_graph_io.c graph_io_deepvqe.h graph_io_ulcnet.h $(STREAM_ROOT)/common/graph_io.h | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_graph_io,,$(STREAM_ROOT)/common/stream_check.c,)

# The block entries against the model streams driven directly, work views, kind / size rejection.
test-block: $(TEST_DEPS) tests/test_aiaec_block.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_block,,,)

# N > 1 against N == 1 (DeepVQE-S; Align-ULCNet's batching is test-packet).
test-batching: MODELS := deepvqe_s=AIAEC_MODEL_ID_E2E
test-batching: $(TEST_DEPS) tests/test_aiaec_batching.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_batching,,,)

# The _freq family against the PCM family around an external AcStft / AcIstft.
test-freq: $(TEST_DEPS) tests/test_aiaec_freq.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_freq,,,)

# NaN / Inf / over-limit input refused before any state change; the accepted limits.
test-nonfinite: $(TEST_DEPS) tests/test_aiaec_nonfinite.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_nonfinite,,,)

# Short and misaligned pools refused, pool sizes pinned.
test-pool-gates: $(TEST_DEPS) tests/test_aiaec_pool_gates.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_pool_gates,,,)

# The state generation: 1 after init, its steps on reset and on every run status.
test-state-generation: $(TEST_DEPS) tests/test_aiaec_state_generation.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_state_generation,,,)

# The output trails the input by one model hop, every N, and a pulse comes back one model hop later.
test-latency: $(TEST_DEPS) tests/test_aiaec_latency.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_latency,,,)

# Align-ULCNet's packet graph against a host accelerator that implements frame_reset; the hybrid model only.
test-packet: MODELS := align_ulcnet=AIAEC_MODEL_ID_HYBRID
test-packet: $(TEST_DEPS) tests/test_aiaec_packet.c | _cfg_guard
	$(call RUN_PER_MODEL,test_aiaec_packet,,,)

test: test-model-id test-graph-io test-block test-batching test-freq test-nonfinite test-pool-gates \
	test-state-generation test-latency test-packet

# graph-io-dumper: tests/dump_graph_io.c prints the rows of both graph tables with the libraries' layout versions;
# AIAEC/tests/test_aiaec_bind_info_pin.py compares them with a fresh export. Prints the binary path.
$(OBJ_DIR)/dump_graph_io: tests/dump_graph_io.c graph_io_deepvqe.h graph_io_ulcnet.h $(STREAM_ROOT)/common/graph_io.h | _cfg_guard
	$(CC) $(CFLAGS) tests/dump_graph_io.c -lm -o "$@"

graph-io-dumper: $(OBJ_DIR)/dump_graph_io
	@echo "$(abspath $(OBJ_DIR))/dump_graph_io"

# work-dumper: tests/dump_work.c once per model, the paths printed in MODELS order (deepvqe_s, then align_ulcnet).
# AIAEC/tests/test_aiaec_bind_info_pin.py runs them and compares the StreamWork views of a real pre call with the export.
work-dumper: $(TEST_DEPS) tests/dump_work.c | _cfg_guard
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec#*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -D$(MODEL_DEFINE)=$$id tests/dump_work.c $(TEST_LIBS) $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/dump_work_$$tag"; \
	  echo "$(abspath $(OBJ_DIR))/dump_work_$$tag"; \
	done

# packet-driver: tests/packet_driver.c (the hybrid model's _freq family behind a binary stdin/stdout protocol, N chosen
# per request); prints the binary path for AIAEC/tests/test_aiaec_packet_ort.py.
packet-driver: $(TEST_DEPS) tests/packet_driver.c | _cfg_guard
	@$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/packet_driver.c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/packet_driver"
	@echo "$(abspath $(OBJ_DIR))/packet_driver"

clean::
	+$(MAKE) --no-print-directory -C deepvqe_s clean
	+$(MAKE) --no-print-directory -C ulcnet clean
	+$(MAKE) --no-print-directory -C front clean
