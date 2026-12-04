# Shared stream/ helpers: the header-only run contract stream_run.h (StreamMemReq, StreamWiring, StreamWork,
# STREAM_RUN_* statuses; library-internal, see its top comment), the library-internal stream_mem.h (carve, hash,
# saturate, input range check, pool descriptor, tensor-view setters), the graph table machinery graph_io.h (row lookup,
# expansion with state peers; included by ainr.c / aiaec.c), the shared Makefile machinery stream.mk, and the SDK-free
# debug checker stream_check.{h,c} (opened ports, block work; its own archive libstream_check.a, never part of a
# product library; the board samples do not link it).
# Standalone: `make -C stream/common` builds libstream_check.a (`print-lib-path` prints it); `make -C stream/common
# test` builds and runs the unit tests, the C99 / C++ compile of stream_run.h, the customer header set check and the
# no-stdio audit.
STREAM_ROOT := ..
LIB_NAME := libstream_check.a
SOURCES := stream_check.c
HEADERS := stream_check.h stream_run.h
WERROR ?= 1

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers

TEST_WIRINGS = tests/stream_test.h tests/stream_test_work.h stream_check.h stream_run.h

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR)/test_stream_check: tests/test_stream_check.c stream_check.c $(TEST_WIRINGS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_stream_check.c stream_check.c -lm -o "$@"

test-stream-check: $(BUILD_DIR)/test_stream_check
	"$(BUILD_DIR)/test_stream_check"

# stream_mem.h needs the shared common headers and the audiolib archive (fft_get_mem_size); stream_check.* is built
# without them.
$(BUILD_DIR)/test_stream_mem: tests/test_stream_mem.c stream_mem.h stream_run.h tests/stream_test.h $(COMMON_HEADERS) $(COMMON_LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) tests/test_stream_mem.c "$(COMMON_LIB)" -lm -o "$@"

test-stream-mem: $(BUILD_DIR)/test_stream_mem
	"$(BUILD_DIR)/test_stream_mem"

$(BUILD_DIR)/test_graph_io: tests/test_graph_io.c tests/stream_test.h tests/stream_test_work.h graph_io.h stream_run.h stream_check.c stream_check.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_graph_io.c stream_check.c -o "$@"

test-graph-io: $(BUILD_DIR)/test_graph_io
	"$(BUILD_DIR)/test_graph_io"

# stream_run.h: constants and layout of the run contract, built as C99 -Wpedantic (-Werror under WERROR=1): the
# test includes stream_run.h first and twice, so the header stands alone and its guard holds.
$(BUILD_DIR)/test_stream_run: tests/test_stream_run.c tests/stream_test.h stream_run.h graph_io.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 -Wpedantic tests/test_stream_run.c -o "$@"

test-stream-run: $(BUILD_DIR)/test_stream_run
	"$(BUILD_DIR)/test_stream_run"

# stream_run.h as the only include: a C++11 program that is compiled and run.
check-stream-run: stream_run.h tests/stream_run_cxx_probe.cpp | $(BUILD_DIR)
	$(CXX) -std=c++11 -Wall -Wextra -Wpedantic -Werror -I. tests/stream_run_cxx_probe.cpp -o "$(BUILD_DIR)/stream_run_cxx_probe"
	"$(BUILD_DIR)/stream_run_cxx_probe"
	@echo "check-stream-run: PASS"

# Each product's customer headers compile as C99 -Wpedantic and as C++11 with that product's root alone (audiolib
# roots only for ainr_bridge.h), the run-contract block of ainr.h and aiaec.h equals stream_run.h's, and every function
# of the set keeps C linkage (tests/check_public_headers.sh).
check-public-headers:
	sh tests/check_public_headers.sh "$(CC)" "$(CXX)" "$(COMMON_DIR)" "$(BUILD_DIR)/public_headers"

test: test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers audit-no-stdio
