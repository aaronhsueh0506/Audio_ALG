# DeepVQE-S stream archive: lib/aiaec/deepvqe_s (grid, model_io, process, prepost) and the stream, one archive.
# `make test` runs the tests below against that archive.
STREAM_ROOT := ../..
LIB_NAME := libdeepvqe_stream.a
LIB_DIR := ../../../lib/aiaec/deepvqe_s
SOURCES := $(LIB_DIR)/deepvqe_grid.c $(LIB_DIR)/deepvqe_model_io.c $(LIB_DIR)/deepvqe_process.c \
	$(LIB_DIR)/deepvqe_prepost.c deepvqe_stream.c
HEADERS := $(wildcard $(LIB_DIR)/*.h) deepvqe_stream.h $(STREAM_ROOT)/common/stream_mem.h $(STREAM_ROOT)/common/stream_run.h
STREAM_INCLUDES := -I$(LIB_DIR) -I$(STREAM_ROOT)/common

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-lifecycle test-freq-only verify-vs-sample

TEST_DEPS := $(LIB) $(COMMON_LIB) $(COMMON_HEADERS) $(STREAM_ROOT)/common/tests/stream_test.h

# $(1): the test's source name.
define BUILD_RUN
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -I$(STREAM_ROOT)/common/tests tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(1)"
	"$(OBJ_DIR)/$(1)" $(2)
endef

# The call lifecycle: pool gates, status table, range refusal, all-or-none output, state generation.
test-lifecycle: $(TEST_DEPS) tests/lifecycle.c | _cfg_guard
	$(call BUILD_RUN,lifecycle)

# The spectrum-only stream against a full one, in an exact pool between canaries.
test-freq-only: $(TEST_DEPS) tests/freq_only.c | _cfg_guard
	$(call BUILD_RUN,freq_only)

# The stream against an independent re-implementation of the board sample's loop; the second run shifts one frame.
verify-vs-sample: $(TEST_DEPS) tests/verify_vs_sample.c | _cfg_guard
	$(call BUILD_RUN,verify_vs_sample)
	"$(OBJ_DIR)/verify_vs_sample" --inject-shift

test: verify-vs-sample test-freq-only test-lifecycle
