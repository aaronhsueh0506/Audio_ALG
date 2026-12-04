# The sample-rate bridge between an 8 / 16 kHz host and the 48 kHz model grid. The test links the archive and audiolib;
# no DFN2, no ERB tables.
STREAM_ROOT := ../..
LIB_NAME := libainr_bridge.a
SOURCES := ainr_bridge.c

include $(STREAM_ROOT)/common/stream.mk

TEST_BIN := $(OBJ_DIR)/test_ainr_bridge

.PHONY: test

$(TEST_BIN): tests/test_ainr_bridge.c $(TEST_DEPS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(TEST_CPPFLAGS) tests/test_ainr_bridge.c $(TEST_LIBS) $(LDFLAGS) -lm -o "$@"

test: $(TEST_BIN)
	"$(TEST_BIN)"
