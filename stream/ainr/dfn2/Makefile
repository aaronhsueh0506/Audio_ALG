# The DFN2 model stream and the lib core it runs (lib/ainr/dfn2), one archive for the full and the mask-only model:
# DFN2GridSpec.mask_only picks the model at run time. The tests take the grid's model from -DDFN2_TEST_MASK_ONLY (0 / 1)
# and run once per model.
STREAM_ROOT := ../..
LIB_NAME := libdfn2_stream.a
CORE := ../../../lib/ainr/dfn2
SOURCES := $(CORE)/dfn2_grid.c $(CORE)/dfn2_process.c $(CORE)/dfn2_model_io.c $(CORE)/dfn2_prepost.c dfn2_stream.c
HEADERS := dfn2_stream.h $(wildcard $(CORE)/*.h) ../../common/stream_mem.h ../../common/stream_run.h
STREAM_INCLUDES := -I$(CORE) -I../../common -I../../common/tests -Itests
MODELS := full=0 mask_only=1
MODEL_DEFINE := DFN2_TEST_MASK_ONLY
ifneq ($(origin MASK_ONLY),undefined)
$(error MASK_ONLY is gone: one archive runs the full and the mask-only model (DFN2GridSpec.mask_only))
endif

include $(STREAM_ROOT)/common/stream.mk

TEST_DEPS := $(LIB) $(wildcard tests/*.h) ../ainr_erb_file.h ../../common/tests/stream_test.h $(COMMON_LIB) $(COMMON_HEADERS)

.PHONY: test test-check-erb-file verify-vs-sample test-lifecycle test-freq-only test-freq-entries test-pool-size \
	test-packet-equiv test-lookahead-blocks test-erb-partition check-header-cxx

# The sample-side ERB file reader (../ainr_erb_file.h) against dfn2_stream_init.
test-check-erb-file: tests/check_erb_file.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,check_erb_file,,,)
# dfn2_stream against an independent re-implementation of the board sample's own loop, built directly against
# lib/ainr/dfn2 + audiolib (never against dfn2_stream.c's internals); --inject-shift proves the comparison can fail.
verify-vs-sample: tests/verify_vs_sample.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,verify_vs_sample,,,)
	$(call RUN_PER_MODEL,verify_vs_sample,,,--inject-shift)
# The call lifecycle: gates, refused runs per tensor, range refusals, generation table, warm-up, run-status table, grid identity.
test-lifecycle: tests/lifecycle.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,lifecycle,,,)
# The freq_only context against a full one.
test-freq-only: tests/freq_only.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,freq_only,,,)
# The spectrum entries: latency matrix, stale-pool gate, refusals, warm-up and generation.
test-freq-entries: tests/freq_entries.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,freq_entries,,,)
test-pool-size: tests/pool_size.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,pool_size,,,)
# Calls of N > 1 frames against N one-frame calls of the same stand-in accelerator.
test-packet-equiv: tests/packet_equiv.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,packet_equiv,,,)
# Calls of N > 1 frames on a mask_lookahead > 0 grid against a one-frame reference of the same stand-in accelerator.
test-lookahead-blocks: tests/lookahead_blocks.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,lookahead_blocks,,,)
# The inverse ERB table check (partition of unity).
test-erb-partition: tests/erb_partition.c $(TEST_DEPS) | _cfg_guard
	$(call RUN_PER_MODEL,erb_partition,,,)

test: test-check-erb-file verify-vs-sample test-lifecycle test-freq-only test-freq-entries test-pool-size test-packet-equiv \
	test-lookahead-blocks test-erb-partition check-header-cxx

# check-header-cxx: a C++ consumer of the DFN2 headers (tests/cxx_consumer.cpp) must reference no mangled symbol;
# a generated probe calling one C++-linkage function must show one, so the scan is shown able to fail.
CXX_PROBE_FLAGS = -std=c++11 -Wall -Wextra -Werror $(filter -I% -D%,$(CFLAGS))
check-header-cxx: tests/cxx_consumer.cpp $(HEADERS)
	@mkdir -p "$(OBJ_DIR)"
	$(CXX) $(CXX_PROBE_FLAGS) -c tests/cxx_consumer.cpp -o "$(OBJ_DIR)/cxx_consumer.o"
	@printf 'int dfn2_cxx_control(int v);\nint dfn2_cxx_probe(int v) { return dfn2_cxx_control(v); }\n' > "$(OBJ_DIR)/cxx_control.cpp"
	$(CXX) $(CXX_PROBE_FLAGS) -c "$(OBJ_DIR)/cxx_control.cpp" -o "$(OBJ_DIR)/cxx_consumer_control.o"
	@mangled="$$(nm -u "$(OBJ_DIR)/cxx_consumer.o" | grep -E '(^|[ ])_?_Z' || true)"; \
	if [ -n "$$mangled" ]; then echo "FAIL: C++ linkage leaked from the DFN2 headers:" >&2; echo "$$mangled" >&2; exit 1; fi; \
	nm -u "$(OBJ_DIR)/cxx_consumer.o" | grep -Eq '(^|[ ])_?dfn2_state_mem_size$$' || { echo "FAIL: dfn2_state_mem_size not referenced with C linkage" >&2; exit 1; }; \
	nm -u "$(OBJ_DIR)/cxx_consumer_control.o" | grep -Eq '(^|[ ])_?_Z[0-9]+dfn2_cxx_control' || { echo "FAIL: positive control shows no mangled reference" >&2; exit 1; }; \
	echo "check-header-cxx: PASS (every DFN2 call from C++ has C linkage)"
