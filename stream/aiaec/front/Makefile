# aiaec_front: the linear AEC and delay policy in front of the hybrid model, libaiaec_front.a. It links the AEC library
# (sibling checkout, lib/deps.mk) and calls aiaec_*, so its tests link the three AIAEC archives too.
STREAM_ROOT := ../..
LIB_NAME := libaiaec_front.a
SOURCES := aiaec_front.c
PROFILE ?= 1
STREAM_INCLUDES = -I.. -I$(AEC_DIR)/include -DAEC_STAGE_TIMING=$(PROFILE)
NO_STDIO ?= 0
DEBUG ?= 0
TOOLCHAIN_CHECK ?= 1

include $(STREAM_ROOT)/common/stream.mk

.PHONY: test test-front-events test-front-scene test-front-block test-front-block-48k test-front-oneshot \
	test-front-refusal audit-libaiaec-no-aec audit-front-exports part-libs _aec_lib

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

# The AIAEC archives, built before a test links them: libaiaec.a and both model streams (aiaec.c references both); each
# path is asked of its directory the first time a recipe uses it.
PART_DIRS := .. ../deepvqe_s ../ulcnet
$(eval $(call SUB_LIB,AIAEC_LIB,..,PARENT_FWD))
$(eval $(call SUB_LIB,DEEPVQE_LIB,../deepvqe_s,PARENT_FWD))
$(eval $(call SUB_LIB,ULCNET_LIB,../ulcnet,PARENT_FWD))
TEST_LIBS = "$(LIB)" "$(AIAEC_LIB)" "$(DEEPVQE_LIB)" "$(ULCNET_LIB)" "$(AEC_LIB)" "$(COMMON_LIB)"

part-libs:
	+@for d in $(PART_DIRS); do $(MAKE) --no-print-directory -C $$d $(PARENT_FWD) lib >/dev/null || exit 1; done

TEST_DEPS += part-libs _aec_lib $(wildcard tests/*.h) ../tests/align_edge.h

test-front-events: $(TEST_DEPS) tests/test_front_events.c
	$(call BUILD_RUN,test_front_events)

test-front-scene: $(TEST_DEPS) tests/test_front_scene.c
	$(call BUILD_RUN,test_front_scene)

test-front-block: $(TEST_DEPS) tests/test_front_block.c
	$(call BUILD_RUN,test_front_block)

# test_front_block at 48 kHz / fft 1024 (hop 512), N = 1 and N = 2; the scene delay is the 16 kHz scene's 480 scaled to 48 kHz.
BLOCK_48K_TEST_FLAGS := -DBLK_SR=48000 -DBLK_FFT=1024 -DBLK_PN=2 -DBLK_BLOCKS=240 -DBLK_DELAY=1440
test-front-block-48k: $(TEST_DEPS) tests/test_front_block.c
	$(call BUILD_RUN,test_front_block,$(BLOCK_48K_TEST_FLAGS),test_front_block_48k)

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

# Every aiaec_front_* function aiaec.h declares is exported by libaiaec_front.a. The same lookup against libaiaec.a, which
# has none of them, must miss: otherwise the check could not fail.
FRONT_FUNCS := $(shell sed -nE '/^static /d; s/^[A-Za-z][A-Za-z0-9_ *]*[ *](aiaec_front_[a-z0-9_]+)[()].*/\1/p' ../aiaec.h)
audit-front-exports: $(LIB) part-libs
	@set -e; \
	test -n "$(FRONT_FUNCS)" || { echo "FAIL: no aiaec_front_* declaration found in aiaec.h" >&2; exit 1; }; \
	for sym in $(FRONT_FUNCS); do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	test -s "$(AIAEC_LIB)" && nm "$(AIAEC_LIB)" 2>/dev/null | grep -Eq " T _?aiaec_init$$" || { echo "FAIL: control: nm cannot read aiaec_init from $(AIAEC_LIB)" >&2; exit 1; }; \
	first="$(firstword $(FRONT_FUNCS))"; \
	if nm "$(AIAEC_LIB)" 2>/dev/null | grep -Eq " T _?$$first$$"; then echo "FAIL: control: $(AIAEC_LIB) exports $$first; the lookup cannot fail" >&2; exit 1; fi; \
	echo "audit-front-exports: PASS ($(words $(FRONT_FUNCS)) functions of aiaec.h exported by libaiaec_front.a; control: libaiaec.a has none)"

test: test-front-events test-front-scene test-front-block test-front-block-48k test-front-oneshot test-front-refusal audit-libaiaec-no-aec audit-front-exports
