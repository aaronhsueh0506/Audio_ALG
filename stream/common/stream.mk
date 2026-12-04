# Shared Makefile machinery of the stream/ modules. A module Makefile sets these, then includes this file and keeps
# only its own targets:
#   STREAM_ROOT       path from the module directory to stream/ (stream/ainr/dfn2: ../..)
#   LIB_NAME          the archive's file name
#   SOURCES           the archive's sources, relative to the module directory (their directories are searched)
#   HEADERS           what an object depends on (headers of SOURCES and of what they include)
#   STREAM_INCLUDES   -I flags beyond -I. (the module's lib directory, stream/common)
#   WERROR            default 0; a module may default it to 1 (?=) before the include
#   MODELS, MODEL_DEFINE   for RUN_PER_MODEL: `tag=ID ...` and the macro name that carries the ID
#   TEST_LIBS         what a test links after its own sources (default: the archive, then audiolib)
# Provides: CC CXX AR CFLAGS LDFLAGS (defaults), SIMD BACKEND WERROR EXTRA_CFLAGS handling, COMMON_LIB and
# COMMON_HEADERS, SIMD_CPPFLAGS, BUILD_DIR OBJ_DIR LIB LIB_OBJECTS, the object rule, the test recipes RUN_PER_MODEL and
# BUILD_RUN, and the targets all lib print-lib-path print-sources audit-no-stdio clean (clean:: also takes extra
# recipes) _cfg_guard.

ifeq ($(strip $(STREAM_ROOT)),)
$(error STREAM_ROOT must be set before including stream.mk)
endif
ifeq ($(strip $(LIB_NAME)),)
$(error LIB_NAME must be set before including stream.mk)
endif

CC ?= cc
CXX ?= c++
AR ?= ar
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
# The hook for a caller's own flags (e.g. a cross-compile -arch/--target); lib/deps.mk forwards it to sub-makes.
EXTRA_CFLAGS ?=
LDFLAGS ?=
WERROR ?= 0
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif
override CFLAGS += -ffp-contract=off -fno-math-errno -I. $(STREAM_INCLUDES) $(EXTRA_CFLAGS)
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif

include $(STREAM_ROOT)/../lib/deps.mk

$(eval $(call RESOLVE_COMMON_LIB))
override CFLAGS += -I$(COMMON_DIR)/include -I$(COMMON_DIR)
COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

$(eval $(call CHECK_01,SIMD))
SIMD_CPPFLAGS :=
ifeq ($(SIMD),0)
SIMD_CPPFLAGS += -DSIMD_KERNELS_FORCE_SCALAR
endif

BUILD_DIR ?= build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) LDFLAGS=$(LDFLAGS) SIMD=$(SIMD) SIMD_CPPFLAGS=$(SIMD_CPPFLAGS) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)

LIB := $(OBJ_DIR)/$(LIB_NAME)
LIB_OBJECTS := $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(basename $(notdir $(SOURCES)))))
VPATH := $(filter-out ./,$(sort $(dir $(SOURCES))))
TEST_LIBS ?= "$(LIB)" "$(COMMON_LIB)"

.PHONY: all lib print-lib-path print-sources audit-no-stdio clean _cfg_guard

all: lib

lib: $(LIB)

print-lib-path:
	@echo "$(abspath $(LIB))"

print-sources:
	@printf '%s\n' "$(SOURCES)"

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/%.o: %.c $(HEADERS) | _cfg_guard
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) -MMD -MP -c -o "$@" "$<"

-include $(LIB_OBJECTS:.o=.d)

$(LIB): $(LIB_OBJECTS) | _cfg_guard
	rm -f "$@"
	$(AR) rcs "$@" $^

# audit-no-stdio: $(LIB) has no undefined stdio reference; recipe in lib/deps.mk.
audit-no-stdio: $(LIB)
	$(AUDIT_NO_STDIO_RECIPE)

clean::
	rm -rf "$(BUILD_DIR)"

# One test source built and run once per model of MODELS (tag=ID words), each linked with TEST_LIBS and given the
# model's ID as -D$(MODEL_DEFINE)=ID:
#   $(call RUN_PER_MODEL,<tests/NAME.c without .c>,<extra cflags>,<extra sources>,<run arguments>)
# e.g. test-lifecycle: $(TEST_DEPS) | _cfg_guard
#	$(call RUN_PER_MODEL,lifecycle,,,)
# builds $(OBJ_DIR)/<NAME>_<tag>; the first failing build or run stops the target.
define RUN_PER_MODEL
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec#*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(2) -D$(MODEL_DEFINE)=$$id tests/$(1).c $(3) $(TEST_LIBS) $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/$(1)_$$tag"; \
	  "$(OBJ_DIR)/$(1)_$$tag" $(4); \
	done
endef

# One test source built against TEST_LIBS and run once:
#   $(call BUILD_RUN,<tests/NAME.c without .c>,<extra cflags>,<binary name, default NAME>,<run arguments>)
define BUILD_RUN
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(2) tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(or $(3),$(1))"
	"$(OBJ_DIR)/$(or $(3),$(1))" $(4)
endef
