# Build configuration shared by stream.mk and stream/Makefile. The includer sets
#   STREAM_ROOT       path from its directory to stream/
#   LIB_NAME          its archive's file name (part of the configuration signature)
#   STREAM_CFLAGS     flags appended to CFLAGS after the defaults (lazily expanded: include paths, EXTRA_CFLAGS); may be empty
# and may set CFLAGS ?= (a default of its own), EXTRA_CFLAGS, SIMD, BACKEND, WERROR and BUILD_DIR before the include. This
# file defines no target and includes only lib/deps.mk.
# Provides: CC CXX AR CFLAGS LDFLAGS EXTRA_CFLAGS defaults, the SIMD / BACKEND / WERROR checks, COMMON_DIR and COMMON_LIB,
# SIMD_CPPFLAGS, TEST_CPPFLAGS, CC_TARGET_SIG, CFG_SIG_PAYLOAD, CFG_SIG, BUILD_DIR and OBJ_DIR
# (BUILD_DIR/simd<SIMD>-<CFG_SIG>).

CC ?= cc
CXX ?= c++
AR ?= ar
# The hook for a caller's own flags (e.g. a cross-compile -arch/--target); lib/deps.mk forwards it to sub-makes.
EXTRA_CFLAGS ?=
LDFLAGS ?=
WERROR ?= 0
SIMD ?= 1
override SIMD := $(strip $(SIMD))
BACKEND ?= ne10
ifneq ($(BACKEND),ne10)
$(error BACKEND must be ne10 (got '$(BACKEND)'): ne10 is the only FFT backend)
endif

include $(STREAM_ROOT)/../lib/deps.mk

$(eval $(call RESOLVE_COMMON_LIB))
$(eval $(call CHECK_01,SIMD))
SIMD_CPPFLAGS :=
ifeq ($(SIMD),0)
SIMD_CPPFLAGS += -DSIMD_KERNELS_FORCE_SCALAR
endif

# Test and tool programs only, never a library object: the test helpers call posix_memalign, which -std=c11 hides on glibc.
TEST_CPPFLAGS := -D_POSIX_C_SOURCE=200112L

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
ifeq ($(WERROR),1)
override CFLAGS += -Werror
endif
override CFLAGS += -ffp-contract=off -fno-math-errno $(STREAM_CFLAGS)

BUILD_DIR ?= build
override CC_TARGET_SIG := $(TARGET_ABI_SIGNATURE)
CFG_SIG_PAYLOAD := CC_TARGET_SIG=$(CC_TARGET_SIG) CC=$(CC) AR=$(AR) CFLAGS=$(CFLAGS) LDFLAGS=$(LDFLAGS) SIMD=$(SIMD) SIMD_CPPFLAGS=$(SIMD_CPPFLAGS) BACKEND=$(BACKEND) WERROR=$(WERROR) COMMON_LIB=$(COMMON_LIB) LIB_NAME=$(LIB_NAME)
CFG_SIG := $(shell printf '%s' "$(CFG_SIG_PAYLOAD)" | cksum | cut -d' ' -f1)
OBJ_DIR := $(BUILD_DIR)/simd$(SIMD)-$(CFG_SIG)
