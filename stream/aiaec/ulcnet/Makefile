# Align-ULCNet stream archive: lib/aiaec/ulcnet (grid, model_io, process, prepost) and the stream, one archive.
# `make test` runs the tests below against that archive.
STREAM_ROOT := ../..
LIB_NAME := libulcnet_stream.a
LIB_DIR := ../../../lib/aiaec/ulcnet
SOURCES := $(LIB_DIR)/ulcnet_grid.c $(LIB_DIR)/ulcnet_model_io.c $(LIB_DIR)/ulcnet_process.c \
	$(LIB_DIR)/ulcnet_prepost.c ulcnet_stream.c
HEADERS := $(wildcard $(LIB_DIR)/*.h) ulcnet_stream.h $(STREAM_ROOT)/common/stream_mem.h $(STREAM_ROOT)/common/stream_run.h
STREAM_INCLUDES := -I$(LIB_DIR) -I$(STREAM_ROOT)/common

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-lifecycle test-freq-only test-freq-entries test-pcm-events verify-vs-sample

TEST_DEPS := $(LIB) $(COMMON_LIB) $(COMMON_HEADERS) $(STREAM_ROOT)/common/tests/stream_test.h

# $(1): the test's source name.
define BUILD_RUN
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -I$(STREAM_ROOT)/common/tests tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(1)"
	"$(OBJ_DIR)/$(1)" $(2)
endef

# The call lifecycle: pool gates, status table, reprime, fault outcomes, range refusal against a twin.
test-lifecycle: $(TEST_DEPS) tests/lifecycle.c | _cfg_guard
	$(call BUILD_RUN,lifecycle)

# The spectrum-only stream against a full one, in an exact pool between canaries.
test-freq-only: $(TEST_DEPS) tests/freq_only.c | _cfg_guard
	$(call BUILD_RUN,freq_only)

# The spectrum entries against expectations built in the test.
test-freq-entries: $(TEST_DEPS) tests/freq_entries.c | _cfg_guard
	$(call BUILD_RUN,freq_entries)

# The PCM entries through alignment events against the spectrum entries around the caller's own framing.
test-pcm-events: $(TEST_DEPS) tests/pcm_events.c | _cfg_guard
	$(call BUILD_RUN,pcm_events)

# The stream against an independent re-implementation of the board sample's loop; the second run shifts one frame.
verify-vs-sample: $(TEST_DEPS) tests/verify_vs_sample.c | _cfg_guard
	$(call BUILD_RUN,verify_vs_sample)
	"$(OBJ_DIR)/verify_vs_sample" --inject-shift

test: verify-vs-sample test-freq-entries test-pcm-events test-freq-only test-lifecycle
