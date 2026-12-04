# The sample-rate bridge between an 8 / 16 kHz host and the 48 kHz model grid. The test links the archive and audiolib;
# no DFN2, no ERB tables.
STREAM_ROOT := ../..
LIB_NAME := libainr_bridge.a
SOURCES := ainr_bridge.c
HEADERS := ainr_bridge.h ainr_bridge_internal.h ../../common/stream_mem.h
STREAM_INCLUDES := -I../../common -I../../common/tests

include $(STREAM_ROOT)/common/stream.mk

TEST_BIN := $(OBJ_DIR)/test_ainr_bridge

.PHONY: test

$(TEST_BIN): tests/test_ainr_bridge.c $(LIB) ../../common/tests/stream_test.h $(COMMON_LIB) $(COMMON_HEADERS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/test_ainr_bridge.c $(TEST_LIBS) $(LDFLAGS) -lm -o "$@"

test: $(TEST_BIN)
	"$(TEST_BIN)"
