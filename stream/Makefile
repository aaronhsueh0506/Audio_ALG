# The customer archive of the AI products, one archive for every model: aiaec.o (the AIAEC entries over both AEC
# models), ainr.o (the AINR entries over the NR models) and the model streams and cores they call, assembled from the
# sub-makes' archives (libaiaec.a, libdeepvqe_stream.a, libulcnet_stream.a, libainr.a, libdfn2_stream.a; every member
# name is distinct). ainr_bridge, aiaec_front and audiolib stay their own archives. `make -C stream` builds it
# (`print-lib-path` prints it, `print-sources` the sources an SDK makefile compiles for the same archive); `make -C
# stream test` force-loads the whole archive with audiolib into one program (a duplicate symbol fails the link), links
# the same set as a shared object, walks every model id of ainr.h and aiaec.h (tests/test_ai_audio.c) and audits the
# members and exports.
CC ?= cc
AR ?= ar
RANLIB ?= ranlib
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -Wpedantic
EXTRA_CFLAGS ?=
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif
WERROR ?= 0
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif
# PIC=1 compiles the parts with -fPIC (their own build directories), the way an SDK builds a shared object; on an ELF
# host the shared-object probe of test-link runs only then (Darwin objects are position independent as built).
PIC ?= 0
ifeq ($(PIC),1)
override EXTRA_CFLAGS += -fPIC
endif
override CFLAGS += -ffp-contract=off -fno-math-errno $(EXTRA_CFLAGS)
LIB_NAME ?= libai_audio.a
# The merged archive takes the parts' default DFN2 variant; MASK_ONLY is not a knob here (it would reach the ainr
# sub-makes through MAKEFLAGS and merge the lite objects under the full archive's path).
ifneq ($(origin MASK_ONLY),undefined)
$(error MASK_ONLY is not a knob of the merged archive)
endif

include ../lib/deps.mk
$(eval $(call RESOLVE_COMMON_LIB))
$(eval $(call CHECK_01,SIMD))
$(eval $(call CHECK_01,PIC))

FWD = BACKEND=$(BACKEND) SIMD=$(SIMD) $(TOOLCHAIN_FWD)

# The sub-makes whose archives are merged; each part keeps its own archive for its own tests and lists its sources with
# `print-sources`, which print-sources below aggregates (an SDK makefile compiles that list into the same archive) and
# audit-symbols pins the member set to.
PARTS := aiaec aiaec/deepvqe_s aiaec/ulcnet ainr ainr/dfn2

BUILD_DIR ?= build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) SIMD=$(SIMD) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB) LIB_NAME=$(LIB_NAME)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)
LIB := $(OBJ_DIR)/$(LIB_NAME)

# The customer include roots: each product's header directory alone.
TEST_ROOTS := -Iainr -Iaiaec
ifeq ($(shell uname -s),Darwin)
WHOLE_ARCHIVE = -Wl,-force_load,$(LIB)
SHARED_OUT = $(OBJ_DIR)/libai_audio_probe.dylib
SHARED_PROBE = 1
else
WHOLE_ARCHIVE = -Wl,--whole-archive $(LIB) -Wl,--no-whole-archive
SHARED_OUT = $(OBJ_DIR)/libai_audio_probe.so
SHARED_PROBE = $(PIC)
endif

.PHONY: all lib print-lib-path print-sources test test-link test-models audit-symbols clean _cfg_guard

all: lib

print-lib-path:
	@echo "$(abspath $(LIB))"

# The sources of every part, relative to this directory.
print-sources:
	@set -e; for d in $(PARTS); do \
	  for s in $$($(MAKE) -s --no-print-directory -C $$d $(FWD) print-sources); do echo "$$d/$$s"; done; done

_cfg_guard:
	$(CFG_GUARD_RECIPE)

# The sub-makes keep their archives fresh (one call each: build, then print the path); the merge is redone only when
# a part archive is newer than the merged one.
lib: | _cfg_guard
	@set -e; m="$(OBJ_DIR)/members"; parts=""; stale=0; \
	for d in $(PARTS); do \
	  a="$$($(MAKE) -s --no-print-directory -C $$d $(FWD) lib print-lib-path | tail -1)"; \
	  test -f "$$a" || { echo "FAIL: $$d built no archive" >&2; exit 1; }; \
	  parts="$$parts $$a"; [ -f "$(LIB)" ] && [ ! "$$a" -nt "$(LIB)" ] || stale=1; \
	done; \
	if [ "$$stale" -eq 0 ]; then echo "lib: $(LIB) is up to date"; exit 0; fi; \
	mkdir -p "$$m"; rm -f "$$m"/*.o; \
	for a in $$parts; do (cd "$$m" && $(AR) x "$$a"); done; \
	rm -f "$(LIB)"; $(AR) rcs "$(LIB)" "$$m"/*.o; \
	echo "lib: $(LIB) ($$(ls "$$m"/*.o | wc -l | tr -d ' ') members)"

# Every member force-loaded into one program with audiolib (a duplicate symbol fails the link), and the same set as a
# shared object (SHARED_PROBE: always on Darwin, with PIC=1 on an ELF host).
test-link: lib
	$(CC) $(CFLAGS) $(TEST_ROOTS) tests/test_ai_audio.c $(WHOLE_ARCHIVE) "$(COMMON_LIB)" -lm -o "$(OBJ_DIR)/test_ai_audio"
	@if [ "$(SHARED_PROBE)" = 1 ]; then \
	  $(CC) -shared $(WHOLE_ARCHIVE) "$(COMMON_LIB)" -lm -o "$(SHARED_OUT)" && echo "test-link: PASS (whole archive and shared object link)"; \
	else echo "test-link: PASS (whole archive links; the shared-object probe needs PIC=1 on this host)"; fi

# Every model id of both headers through get_mem_size, get_graph_info, init, one block and postprocess; NONE and an
# unknown id refused by both libraries. The argument 0: the lite model is still a separate archive variant of the ainr
# part (MASK_ONLY), so this archive must refuse its id.
test-models: test-link
	"$(OBJ_DIR)/test_ai_audio" 0

# The members are exactly the parts' sources; the customer entries are exported; no debug checker, no stdio.
audit-symbols: lib
	@set -e; for s in $$($(MAKE) -s --no-print-directory print-sources); do basename "$$s" .c; done | sort > "$(OBJ_DIR)/members.want"; \
	$(AR) t "$(LIB)" | grep -v '^__' | sed 's/\.o$$//' | sort > "$(OBJ_DIR)/members.have"; \
	cmp -s "$(OBJ_DIR)/members.want" "$(OBJ_DIR)/members.have" || { echo "FAIL: archive members differ from print-sources:" >&2; diff "$(OBJ_DIR)/members.want" "$(OBJ_DIR)/members.have" >&2 || true; exit 1; }; \
	for sym in ainr_get_mem_size ainr_get_graph_info ainr_init ainr_preprocess ainr_postprocess ainr_init_freq \
	           aiaec_get_mem_size aiaec_get_graph_info aiaec_init aiaec_preprocess aiaec_postprocess aiaec_init_freq; do \
	  nm "$(LIB)" 2>/dev/null | grep -Eq " T _?$$sym$$" || { echo "FAIL: $$sym not exported by $(LIB)" >&2; exit 1; }; \
	done; \
	if nm "$(LIB)" 2>/dev/null | grep -Eq 'stream_check_(ports|work)'; then echo "FAIL: $(LIB) carries the debug checker" >&2; exit 1; fi; \
	if nm -u "$(LIB)" 2>/dev/null | grep -Eq '$(STDIO_UNDEF_RE)'; then echo "FAIL: $(LIB) references stdio" >&2; exit 1; fi; \
	echo "audit-symbols: PASS ($$(wc -l < "$(OBJ_DIR)/members.have" | tr -d ' ') members, customer entries exported, no checker, no stdio)"

test: test-models audit-symbols

clean:
	rm -rf "$(BUILD_DIR)"
