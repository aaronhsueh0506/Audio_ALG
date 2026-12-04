# DeepVQE-S stream archive: lib/aiaec/deepvqe_s (grid, model_io, process, prepost) and the stream, one archive.
# `make test` runs the tests below against that archive.
STREAM_ROOT := ../..
LIB_NAME := libdeepvqe_stream.a
LIB_DIR := ../../../lib/aiaec/deepvqe_s
SOURCES := $(LIB_DIR)/deepvqe_grid.c $(LIB_DIR)/deepvqe_model_io.c $(LIB_DIR)/deepvqe_process.c \
	$(LIB_DIR)/deepvqe_prepost.c deepvqe_stream.c
HEADERS := $(wildcard $(LIB_DIR)/*.h) deepvqe_stream.h $(STREAM_ROOT)/common/stream_mem.h $(STREAM_ROOT)/common/stream_run.h
STREAM_INCLUDES := -I$(LIB_DIR) -I$(STREAM_ROOT)/common -I$(STREAM_ROOT)/common/tests

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-lifecycle test-freq-only verify-vs-oracle

TEST_DEPS := $(LIB) $(COMMON_LIB) $(COMMON_HEADERS) $(STREAM_ROOT)/common/tests/stream_test.h

# The call lifecycle: pool gates, status table, range refusal, all-or-none output, state generation.
test-lifecycle: $(TEST_DEPS) tests/lifecycle.c | _cfg_guard
	$(call BUILD_RUN,lifecycle)

# The spectrum-only stream against a full one, in an exact pool between canaries.
test-freq-only: $(TEST_DEPS) tests/freq_only.c | _cfg_guard
	$(call BUILD_RUN,freq_only)

# The stream against an independent re-implementation of its per-hop loop (the oracle); the second run shifts one frame.
verify-vs-oracle: $(TEST_DEPS) tests/verify_vs_oracle.c | _cfg_guard
	$(call BUILD_RUN,verify_vs_oracle)
	"$(OBJ_DIR)/verify_vs_oracle" --inject-shift

test: verify-vs-oracle test-freq-only test-lifecycle
