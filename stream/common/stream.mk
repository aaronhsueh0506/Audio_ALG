# Shared Makefile machinery of the stream/ modules. A module Makefile sets these, then includes this file and keeps
# only its own targets:
#   STREAM_ROOT       path from the module directory to stream/ (stream/ainr/dfn2: ../..)
#   LIB_NAME          the archive's file name
#   SOURCES           the archive's sources, relative to the module directory (their directories are searched)
#   STREAM_INCLUDES   -I flags beyond -I. and stream/common (the module's lib directory)
#   WERROR            default 0; a module may default it to 1 (?=) before the include
#   MODELS, MODEL_DEFINE   for RUN_PER_MODEL and PRINT_PER_MODEL: `tag=ID ...` and the macro name that carries the ID
#   TEST_LIBS         what a test links after its own sources (default: the archive, then audiolib)
#   TEST_DEPS         what a test target depends on (default below); a module appends its own with +=
# Objects depend on the headers their .d files list (-MMD -MP); a target that needs a header list of its own keeps it under
# its own name.
# Provides: the configuration of stream_config.mk (CC CXX AR CFLAGS LDFLAGS, SIMD BACKEND WERROR EXTRA_CFLAGS handling,
# COMMON_LIB, SIMD_CPPFLAGS, BUILD_DIR OBJ_DIR), STREAM_COMMON and STREAM_COMMON_HEADERS, COMMON_HEADERS, LIB LIB_OBJECTS,
# the object rule, the test recipes RUN_PER_MODEL, PRINT_PER_MODEL and BUILD_RUN (each adds TEST_CPPFLAGS), SUB_LIB, and the
# targets all lib print-lib-path print-sources audit-no-stdio clean (clean:: also takes extra recipes) _cfg_guard.

ifeq ($(strip $(STREAM_ROOT)),)
$(error STREAM_ROOT must be set before including stream.mk)
endif
ifeq ($(strip $(LIB_NAME)),)
$(error LIB_NAME must be set before including stream.mk)
endif

STREAM_COMMON := $(STREAM_ROOT)/common
STREAM_COMMON_HEADERS := $(STREAM_COMMON)/stream_mem.h $(STREAM_COMMON)/stream_run.h
# Appended to CFLAGS by stream_config.mk, after the shared defaults.
STREAM_CFLAGS = -I. $(STREAM_INCLUDES) -I$(STREAM_COMMON) -I$(STREAM_COMMON)/tests $(EXTRA_CFLAGS) \
	-I$(COMMON_DIR)/include -I$(COMMON_DIR)

include $(STREAM_COMMON)/stream_config.mk

COMMON_HEADERS := $(wildcard $(COMMON_DIR)/include/*.h $(COMMON_DIR)/utility/*.h)

LIB := $(OBJ_DIR)/$(LIB_NAME)
LIB_OBJECTS := $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(basename $(notdir $(SOURCES)))))
VPATH := $(filter-out ./,$(sort $(dir $(SOURCES))))
TEST_LIBS ?= "$(LIB)" "$(COMMON_LIB)"
TEST_DEPS ?= $(LIB) $(STREAM_COMMON_HEADERS) $(STREAM_COMMON)/tests/stream_test.h $(COMMON_LIB) $(COMMON_HEADERS)

.PHONY: all lib print-lib-path print-sources audit-no-stdio clean _cfg_guard

all: lib

lib: $(LIB)

print-lib-path:
	@echo "$(abspath $(LIB))"

print-sources:
	@printf '%s\n' "$(SOURCES)"

_cfg_guard:
	$(CFG_GUARD_RECIPE)

$(OBJ_DIR)/%.o: %.c | _cfg_guard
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

# The runs of one test binary: it runs bare, then once more per word of the extra-arguments list (one argument each).
#   $(call RUN_BINARY,<path>,<extra arguments>)
# is shell text for a recipe line that has `set -e` before it, e.g. RUN_BINARY,x,--inject-shift: "x"; "x" --inject-shift;
define RUN_BINARY
"$(1)"; $(foreach a,$(2),"$(1)" $(a);)
endef

# One test source built and run once per model of MODELS (tag=ID words), each linked with TEST_LIBS and given the
# model's ID as -D$(MODEL_DEFINE)=ID:
#   $(call RUN_PER_MODEL,<tests/NAME.c without .c>,<extra cflags>,<extra sources>,<extra run arguments>)
# e.g. test-lifecycle: $(TEST_DEPS) | _cfg_guard
#	$(call RUN_PER_MODEL,lifecycle,,,)
# builds $(OBJ_DIR)/<NAME>_<tag> once per model and runs it, then once more per word of the extra run arguments; the
# first failing build or run stops the target.
define RUN_PER_MODEL
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec#*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(TEST_CPPFLAGS) $(2) -D$(MODEL_DEFINE)=$$id tests/$(1).c $(3) $(TEST_LIBS) $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/$(1)_$$tag"; \
	  $(call RUN_BINARY,$(OBJ_DIR)/$(1)_$$tag,$(4)) \
	done
endef

# As RUN_PER_MODEL without the runs: builds the binaries and prints their absolute paths, one per line in MODELS order.
#   $(call PRINT_PER_MODEL,<tests/NAME.c without .c>)
define PRINT_PER_MODEL
	@set -e; for spec in $(MODELS); do \
	  tag=$${spec%%=*}; id=$${spec#*=}; \
	  $(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(TEST_CPPFLAGS) -D$(MODEL_DEFINE)=$$id tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm \
	    -o "$(OBJ_DIR)/$(1)_$$tag"; \
	  echo "$(abspath $(OBJ_DIR))/$(1)_$$tag"; \
	done
endef

# One test source built against TEST_LIBS and run once:
#   $(call BUILD_RUN,<tests/NAME.c without .c>,<extra cflags>,<binary name, default NAME>,<extra run arguments>)
# The binary runs bare, then once more per word of the extra run arguments.
define BUILD_RUN
	$(CC) $(CFLAGS) $(SIMD_CPPFLAGS) $(TEST_CPPFLAGS) $(2) tests/$(1).c $(TEST_LIBS) $(LDFLAGS) -lm -o "$(OBJ_DIR)/$(or $(3),$(1))"
	@set -e; $(call RUN_BINARY,$(OBJ_DIR)/$(or $(3),$(1)),$(4))
endef

# The path of a sub-make's archive, resolved the first time it is read (a plain `make clean` runs no sub-make):
#   $(eval $(call SUB_LIB,<variable>,<directory>,<variable holding the flags forwarded to the sub-make>))
define SUB_LIB
$(1) = $$(eval $(1) := $$$$(shell $$$$(MAKE) -s --no-print-directory -C $(2) $$$$($(3)) print-lib-path | tail -1))$$($(1))
endef
