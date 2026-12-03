# Shared stream/ helpers: the header-only run contract stream_run.h (StreamMemReq, StreamWiring, StreamWork,
# STREAM_RUN_* statuses; library-internal, see its top comment), the library-internal stream_mem.h (carve,
# hash, saturate, input range check), the graph table machinery graph_io.h (row expansion with state peers, lookup; included by ainr.c /
# aiaec.c), the SDK-free debug checker stream_check.{h,c} (opened ports, block work; its own archive
# libstream_check.a, linked by a sample only with SAMPLE_CHECK, never part of a product library).
# Standalone: `make -C stream/common` builds libstream_check.a (`print-lib-path` prints it); `make -C stream/common
# test` builds and runs the four unit tests, the C99 / C++ compile of stream_run.h, the customer header set check and
# the no-stdio audit.
CC ?= cc
CXX ?= c++
AR ?= ar
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
WERROR ?= 1
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif
override CFLAGS += -ffp-contract=off -fno-math-errno -I.
BUILD_DIR ?= build

include ../../lib/deps.mk

# The debug archive is keyed on the toolchain and flags, like every other stream/ archive; the host tests stay in build/.
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) WERROR=$(WERROR)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/lib-$(CFG_SIG)
COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

.PHONY: all lib print-lib-path _cfg_guard test test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers audit-no-stdio clean

CHECK_LIB := $(OBJ_DIR)/libstream_check.a

all: lib

lib: $(CHECK_LIB)

print-lib-path:
	@echo "$(abspath $(CHECK_LIB))"

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/stream_check.o: stream_check.c stream_check.h stream_run.h | _cfg_guard
	$(CC) $(CFLAGS) -c stream_check.c -o "$@"

$(CHECK_LIB): $(OBJ_DIR)/stream_check.o
	rm -f "$@"
	$(AR) rcs "$@" $^

TEST_WIRINGS = tests/stream_test_work.h stream_check.h stream_run.h

$(BUILD_DIR)/test_stream_check: tests/test_stream_check.c stream_check.c $(TEST_WIRINGS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_stream_check.c stream_check.c -lm -o "$@"

test-stream-check: $(BUILD_DIR)/test_stream_check
	"$(BUILD_DIR)/test_stream_check"

# stream_mem.h needs the shared common headers; stream_check.* is built without them.
$(BUILD_DIR)/test_stream_mem: tests/test_stream_mem.c stream_mem.h stream_run.h $(COMMON_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I$(COMMON_DIR)/include -I$(COMMON_DIR) tests/test_stream_mem.c -lm -o "$@"

test-stream-mem: $(BUILD_DIR)/test_stream_mem
	"$(BUILD_DIR)/test_stream_mem"

$(BUILD_DIR)/test_graph_io: tests/test_graph_io.c tests/stream_test_work.h graph_io.h stream_run.h stream_check.c stream_check.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_graph_io.c stream_check.c -o "$@"

test-graph-io: $(BUILD_DIR)/test_graph_io
	"$(BUILD_DIR)/test_graph_io"

# stream_run.h: constants and layout of the run contract.
$(BUILD_DIR)/test_stream_run: tests/test_stream_run.c stream_run.h graph_io.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_stream_run.c -o "$@"

test-stream-run: $(BUILD_DIR)/test_stream_run
	"$(BUILD_DIR)/test_stream_run"

# stream_run.h as the only include: C99 -Wpedantic object, and a C++11 program that is compiled and run.
check-stream-run: stream_run.h tests/stream_run_c99_probe.c tests/stream_run_cxx_probe.cpp | $(BUILD_DIR)
	$(CC) -std=c99 -Wall -Wextra -Wpedantic -Werror -I. -c tests/stream_run_c99_probe.c -o "$(BUILD_DIR)/stream_run_c99_probe.o"
	$(CXX) -std=c++11 -Wall -Wextra -Wpedantic -Werror -I. tests/stream_run_cxx_probe.cpp -o "$(BUILD_DIR)/stream_run_cxx_probe"
	"$(BUILD_DIR)/stream_run_cxx_probe"
	@echo "check-stream-run: PASS"

# Each product's customer headers compile as C99 -Wpedantic and as C++11 with that product's root alone (audiolib
# roots only for ainr_bridge.h), the run-contract block of ainr.h and aiaec.h equals stream_run.h's, and every function
# of the set keeps C linkage (tests/check_public_headers.sh).
check-public-headers:
	sh tests/check_public_headers.sh "$(CC)" "$(CXX)" "$(COMMON_DIR)" "$(BUILD_DIR)/public_headers"

# libstream_check.a must not reference any printf-family symbol; the positive control proves the scan
# would see one.
audit-no-stdio: $(CHECK_LIB) | $(BUILD_DIR)
	@if nm "$(CHECK_LIB)" | grep -Eq '(^|[ _])(v?[sf]?n?printf|puts|putchar|fputs|fwrite|stdout|stderr)$$'; then \
	  echo "audit-no-stdio: libstream_check.a references stdio"; exit 1; fi
	@printf 'int printf(const char *, ...);\nint probe(void){return printf("x");}\n' > "$(BUILD_DIR)/stdio_probe.c"
	@$(CC) -c "$(BUILD_DIR)/stdio_probe.c" -o "$(BUILD_DIR)/stdio_probe.o"
	@if ! nm "$(BUILD_DIR)/stdio_probe.o" | grep -Eq '(^|[ _])(v?[sf]?n?printf|puts|putchar|fputs|fwrite|stdout|stderr)$$'; then \
	  echo "audit-no-stdio: positive control did not match"; exit 1; fi
	@echo "audit-no-stdio: PASS"

test: test-stream-check test-stream-mem test-graph-io test-stream-run check-stream-run check-public-headers audit-no-stdio

clean:
	rm -rf "$(BUILD_DIR)"
