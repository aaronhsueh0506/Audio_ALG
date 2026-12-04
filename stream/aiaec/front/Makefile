# aiaec_front: the linear AEC and delay policy in front of the hybrid model, libaiaec_front.a. It links the AEC library
# (sibling checkout, lib/deps.mk) and calls aiaec_*, so its tests link the three AIAEC archives too.
STREAM_ROOT := ../..
LIB_NAME := libaiaec_front.a
SOURCES := aiaec_front.c
HEADERS := aiaec_front.h aiaec_front_internal.h ../aiaec.h ../aiaec_internal.h \
	$(STREAM_ROOT)/common/stream_mem.h $(STREAM_ROOT)/common/stream_run.h
PROFILE ?= 1
STREAM_INCLUDES = -I.. -I$(STREAM_ROOT)/common -I$(STREAM_ROOT)/common/tests -I$(AEC_DIR)/include -DAEC_STAGE_TIMING=$(PROFILE)
NO_STDIO ?= 0
DEBUG ?= 0
TOOLCHAIN_CHECK ?= 1

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-front-events test-front-scene test-front-block test-front-block-48k test-front-oneshot \
	test-front-refusal audit-libaiaec-no-aec part-libs _aec_lib

# The AEC archive, built for the same target and flags (COMMON_DIR / COMMON_LIB reach its sub-make).
AEC_FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) PROFILE=$(PROFILE) WERROR=$(WERROR) CC='$(CC)' CXX='$(CXX)' \
	EXTRA_CFLAGS='$(EXTRA_CFLAGS)' NO_STDIO=$(NO_STDIO) TOOLCHAIN_CHECK=$(TOOLCHAIN_CHECK) DEBUG=$(DEBUG) \
	AEC_TESTING=0 COMMON_DIR=$(abspath $(COMMON_DIR)) COMMON_LIB="$(COMMON_LIB)"
PARENT_FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)
ifneq ($(MAKECMDGOALS),clean)
AEC_LIB := $(shell $(MAKE) -s --no-print-directory -C $(AEC_DIR) $(AEC_FWD) print-lib-path | tail -1)
ifeq ($(strip $(AEC_LIB)),)
$(error AEC_LIB resolution failed (AEC_DIR=$(AEC_DIR)))
endif
endif

_aec_lib:
	+$(MAKE) --no-print-directory -C $(AEC_DIR) $(AEC_FWD) lib

# The AIAEC archives, built before a test links them: libaiaec.a and both model streams (aiaec.c references both).
PART_DIRS := .. ../deepvqe_s ../ulcnet
PART_LIBS = $(shell for d in $(PART_DIRS); do $(MAKE) -s --no-print-directory -C $$d $(PARENT_FWD) print-lib-path | tail -1; done)
TEST_LIBS = "$(LIB)" $(addprefix ",$(addsuffix ",$(PART_LIBS))) "$(AEC_LIB)" "$(COMMON_LIB)"

part-libs:
	+@for d in $(PART_DIRS); do $(MAKE) --no-print-directory -C $$d $(PARENT_FWD) lib >/dev/null || exit 1; done

TEST_DEPS := $(LIB) part-libs _aec_lib $(STREAM_ROOT)/common/tests/stream_test.h $(wildcard tests/*.h)

# $(1) test source name, $(2) extra compile flags, $(3) the binary name (default: the source name).
define BUILD_RUN
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(2) tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(or $(3),$(1))"
	"$(OBJ_DIR)/$(or $(3),$(1))"
endef

test-front-events: $(TEST_DEPS) tests/test_front_events.c
	$(call BUILD_RUN,test_front_events)

test-front-scene: $(TEST_DEPS) tests/test_front_scene.c
	$(call BUILD_RUN,test_front_scene)

test-front-block: $(TEST_DEPS) tests/test_front_block.c
	$(call BUILD_RUN,test_front_block)

# test_front_block at 48 kHz / fft 1024 (hop 512), N = 1 and N = 2; the scene delay is the 16 kHz scene's 480 scaled to 48 kHz.
test-front-block-48k: $(TEST_DEPS) tests/test_front_block.c
	$(call BUILD_RUN,test_front_block,-DBLK_SR=48000 -DBLK_FFT=1024 -DBLK_PN=2 -DBLK_BLOCKS=240 -DBLK_DELAY=1440,test_front_block_48k)

test-front-oneshot: $(TEST_DEPS) tests/test_front_oneshot.c
	$(call BUILD_RUN,test_front_oneshot)

test-front-refusal: $(TEST_DEPS) tests/test_front_refusal.c
	$(call BUILD_RUN,test_front_refusal)

# libaiaec.a must not contain or reference any symbol the AEC archive defines. The same check run against
# libaiaec_front.a must find some: otherwise the gate could not fail.
audit-libaiaec-no-aec: $(LIB) _aec_lib
	@set -e; \
	aec_syms="$(OBJ_DIR)/aec_defined.txt"; \
	nm -g "$(AEC_LIB)" 2>/dev/null | awk 'NF==3 && $$2 != "U" && $$2 != "u" {print $$3}' | sort -u > "$$aec_syms"; \
	test -s "$$aec_syms" || { echo "FAIL: no AEC symbols read from $(AEC_LIB)" >&2; exit 1; }; \
	overlap() { nm -g "$$1" 2>/dev/null | awk 'NF>=2 {print $$NF}' | sort -u | comm -12 - "$$aec_syms"; }; \
	front_hits="$$(overlap "$(LIB)")"; \
	test -n "$$front_hits" || { echo "FAIL: control: libaiaec_front.a shows no AEC symbols; the audit cannot fail" >&2; exit 1; }; \
	defined="$$(nm -g "$(LIB)" 2>/dev/null | awk 'NF==3 && $$2 != "U" && $$2 != "u" {print $$3}' | grep -Ev '^_?aiaec_front_' || true)"; \
	test -z "$$defined" || { echo "FAIL: libaiaec_front.a defines non-front symbols: $$defined" >&2; exit 1; }; \
	$(MAKE) --no-print-directory -C .. $(PARENT_FWD) lib >/dev/null; \
	lib="$$($(MAKE) -s --no-print-directory -C .. $(PARENT_FWD) print-lib-path)"; \
	hits="$$(overlap "$$lib")"; \
	test -z "$$hits" || { echo "FAIL: $$lib shares symbols with the AEC archive:" >&2; echo "$$hits" >&2; exit 1; }; \
	bad="$$(nm -g "$$lib" 2>/dev/null | awk 'NF>=2 {print $$NF}' | grep -E '^_?(aec|delay_aec)_' || true)"; \
	test -z "$$bad" || { echo "FAIL: $$lib has aec_* symbols: $$bad" >&2; exit 1; }; \
	echo "audit-libaiaec-no-aec: PASS ($$lib; control: libaiaec_front.a overlaps the AEC archive on $$(echo "$$front_hits" | wc -l | tr -d ' ') symbols)"

test: test-front-events test-front-scene test-front-block test-front-block-48k test-front-oneshot test-front-refusal audit-libaiaec-no-aec
