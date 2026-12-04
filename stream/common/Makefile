# Shared stream/ helpers: the header-only run contract stream_run.h (StreamMemReq, StreamWiring, StreamWork, STREAM_RUN_*
# statuses), stream_mem.h (carve, input range check, pool descriptor, tensor-view setters), graph_io.h (graph row lookup
# and expansion), the Makefile machinery stream.mk and stream_config.mk, and the SDK-free debug checker stream_check.{h,c} (opened ports,
# block work) in its own archive libstream_check.a, never part of a product library; the release samples
# do not link it.
# `make -C stream/common` builds libstream_check.a (`print-lib-path` prints it); `make -C stream/common test` runs the
# unit tests, the C99 / C++ compile of stream_run.h, the customer header set check and the no-stdio audit.
STREAM_ROOT := ..
LIB_NAME := libstream_check.a
SOURCES := stream_check.c
WERROR ?= 1

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers

TEST_WIRINGS = tests/stream_test.h tests/stream_test_work.h stream_check.h stream_run.h

$(OBJ_DIR)/test_stream_check: tests/test_stream_check.c stream_check.c $(TEST_WIRINGS) | _cfg_guard
	$(CC) $(CFLAGS) $(TEST_CPPFLAGS) tests/test_stream_check.c stream_check.c -lm -o "$@"

test-stream-check: $(OBJ_DIR)/test_stream_check
	"$(OBJ_DIR)/test_stream_check"

# stream_mem.h needs the shared common headers and the audiolib archive (fft_get_mem_size); stream_check.* is built
# without them.
$(OBJ_DIR)/test_stream_mem: tests/test_stream_mem.c stream_mem.h stream_run.h tests/stream_test.h $(COMMON_HEADERS) $(COMMON_LIB) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(TEST_CPPFLAGS) tests/test_stream_mem.c "$(COMMON_LIB)" -lm -o "$@"

test-stream-mem: $(OBJ_DIR)/test_stream_mem
	"$(OBJ_DIR)/test_stream_mem"

$(OBJ_DIR)/test_graph_io: tests/test_graph_io.c tests/stream_test.h tests/stream_test_work.h graph_io.h stream_run.h stream_check.c stream_check.h | _cfg_guard
	$(CC) $(CFLAGS) $(TEST_CPPFLAGS) tests/test_graph_io.c stream_check.c -o "$@"

test-graph-io: $(OBJ_DIR)/test_graph_io
	"$(OBJ_DIR)/test_graph_io"

# stream_run.h: constants and layout of the run contract, built as C99 -Wpedantic (-Werror under WERROR=1): the
# test includes stream_run.h first and twice, so the header stands alone and its guard holds.
$(OBJ_DIR)/test_stream_run: tests/test_stream_run.c tests/stream_test.h stream_run.h graph_io.h | _cfg_guard
	$(CC) $(CFLAGS) $(TEST_CPPFLAGS) -std=c99 -Wpedantic tests/test_stream_run.c -o "$@"

test-stream-run: $(OBJ_DIR)/test_stream_run
	"$(OBJ_DIR)/test_stream_run"

# stream_run.h as the only include: a C++11 program that is compiled and run.
check-stream-run: stream_run.h tests/stream_run_cxx_probe.cpp | _cfg_guard
	$(CXX) -std=c++11 -Wall -Wextra -Wpedantic -Werror -I. tests/stream_run_cxx_probe.cpp -o "$(OBJ_DIR)/stream_run_cxx_probe"
	"$(OBJ_DIR)/stream_run_cxx_probe"
	@echo "check-stream-run: PASS"

# Each product's customer headers compile as C99 -Wpedantic and as C++11 with that product's root alone (audiolib
# roots only for ainr_bridge.h), the run-contract block of ainr.h and aiaec.h equals stream_run.h's, and every function
# of the set keeps C linkage (tests/check_public_headers.sh).
check-public-headers:
	sh tests/check_public_headers.sh "$(CC)" "$(CXX)" "$(COMMON_DIR)" "$(BUILD_DIR)/public_headers"

test: test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers audit-no-stdio
