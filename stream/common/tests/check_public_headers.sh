#!/bin/sh
# Customer header set (docs/maintenance/models.md, "Customer header set"). The run-contract block of ainr.h and aiaec.h
# (`#ifndef STREAM_COMMON_RUN_H` to its `#endif`, one per header) equals stream_run.h's, and no header of the set names a
# model or a model-internal term. Each customer header compiles on its own with its product's root (a release ships no
# stream_run.h; audiolib roots only for ainr_bridge.h), as C99 -Wpedantic -Werror and as C++11, and the two product
# headers compile in one unit either way round (the shared guard). The whole set with stream_check.h is one C99 unit and
# the same unit as C++11: every ainr_ / aiaec_ / stream_ function it declares is referenced, and the C++ object
# references the same external symbols as the C object, none mangled (header-only static functions have no linkage to
# keep). A positive control each proves the block compare, the name guard and the mangling scan would fire.
# Usage: check_public_headers.sh CC CXX COMMON_DIR BUILD_DIR   (run from stream/common)
set -eu
CC=$1; CXX=$2; COMMON_DIR=$3; OUT=$4
mkdir -p "$OUT"

# The guarded block of $1 (exactly one, closed) on stdout; 1 otherwise.
block() {
    awk '/^#ifndef STREAM_COMMON_RUN_H$/ { n++; p = 1 } p { print } /^#endif \/\* STREAM_COMMON_RUN_H \*\/$/ { p = 0 }
         END { if (n != 1 || p) exit 1 }' "$1"
}
block stream_run.h > "$OUT/run_block.ref" ||
    { echo "check-public-headers: stream_run.h: no single closed run-contract block" >&2; exit 1; }
# Every header under stream/ that defines the guard carries the block; the two product headers must be among them.
copies=$(grep -l '^#define STREAM_COMMON_RUN_H$' ../*/*.h ../*/*/*.h | grep -v '^\.\./common/stream_run\.h$' | sort)
for must in ../ainr/ainr.h ../aiaec/aiaec.h; do
    echo "$copies" | grep -qx "$must" || { echo "check-public-headers: $must carries no run-contract block" >&2; exit 1; }
done
for h in $copies; do
    block "$h" > "$OUT/run_block.h" || { echo "check-public-headers: $h: no single closed run-contract block" >&2; exit 1; }
    cmp -s "$OUT/run_block.ref" "$OUT/run_block.h" ||
        { echo "check-public-headers: $h: run-contract block differs from stream_run.h" >&2; exit 1; }
done
# Positive control: the value of STREAM_WORK_MAX_OUTPUTS changed inside a copy's block is seen (matched on the define, not
# on the text after the value).
sed 's/^\(#define STREAM_WORK_MAX_OUTPUTS[[:space:]][[:space:]]*\)[0-9][0-9]*/\1999/' ../ainr/ainr.h > "$OUT/run_block_mutant.h"
block "$OUT/run_block_mutant.h" > "$OUT/run_block.h"
if cmp -s "$OUT/run_block.ref" "$OUT/run_block.h"; then
    echo "check-public-headers: positive control: a changed block was not seen" >&2; exit 1; fi

# No model name or model-internal term in a customer header, comments included (case-insensitive, matched between
# non-letters: "DFN2" and "Align_ULCNet" hit, "ERB" stays legal).
# "DF" alone is matched case-sensitively and word-bounded, so hex digits and other words stay legal.
DF_RE='(^|[^[:alnum:]_])DF([^[:alnum:]_]|$)'
MODEL_RE='(^|[^[:alpha:]])(dfn|deep[ _-]?filter[[:alpha:]]*|deepvqe|ulcnet|gtcrn|rnnoise|cruse|cagcrn|gru|ccm)([^[:alpha:]]|$)'
CUSTOMER_HEADERS="stream_run.h stream_check.h ../ainr/ainr.h ../aiaec/aiaec.h ../ainr/bridge/ainr_bridge.h
../aiaec/front/aiaec_front.h ../ainr/ainr_erb_file.h"
for h in $CUSTOMER_HEADERS; do
    [ -f "$h" ] || { echo "check-public-headers: $h: customer header not found" >&2; exit 1; }
    if hits=$(grep -nEi "$MODEL_RE" "$h" || grep -nE "$DF_RE" "$h"); then
        echo "check-public-headers: $h: a model name or model-internal term:" >&2
        echo "$hits" >&2; exit 1
    fi
done
# Positive control: each term is seen alone on a line and inside a comment; ERB and near misses are not.
for t in DFN DFN2 DeepFilterNet3 "deep filter" DeepVQE-S Align_ULCNet GTCRN rnnoise_erb CRUSE CAGCRN GRU CCM; do
    for line in "$t" "/* the $t model */"; do
        printf '%s\n' "$line" > "$OUT/model_name_probe.h"
        grep -Eiq "$MODEL_RE" "$OUT/model_name_probe.h" ||
            { echo "check-public-headers: positive control: '$line' was not seen" >&2; exit 1; }
    done
done
printf '/* the DF stage */\n' > "$OUT/model_name_probe.h"
grep -Eq "$DF_RE" "$OUT/model_name_probe.h" ||
    { echo "check-public-headers: positive control: 'DF' was not seen" >&2; exit 1; }
printf '/* ERB tables, an AiaecAlignEvent, a drum, gruel, accommodate, 0xDF, DFT, df */\n' > "$OUT/model_name_probe.h"
if grep -Eiq "$MODEL_RE" "$OUT/model_name_probe.h" || grep -Eq "$DF_RE" "$OUT/model_name_probe.h"; then
    echo "check-public-headers: positive control: a legal word was flagged" >&2; exit 1; fi

# $1 = include roots, the rest = headers: one unit of those headers, C99 and C++11, with those roots only.
alone() {
    roots=$1; shift
    for h in "$@"; do printf '#include "%s"\n' "$h"; done > "$OUT/alone.c"
    # shellcheck disable=SC2086
    "$CC" -std=c99 -Wall -Wextra -Wpedantic -Werror $roots -fsyntax-only "$OUT/alone.c"
    # shellcheck disable=SC2086
    "$CXX" -x c++ -std=c++11 -Wall -Wextra -Wpedantic -Werror $roots -fsyntax-only "$OUT/alone.c"
}
alone "-I../aiaec" aiaec.h
alone "-I../aiaec/front -I../aiaec" aiaec_front.h
alone "-I../ainr" ainr.h
alone "-I../ainr" ainr_erb_file.h
alone "-I../ainr/bridge -I$COMMON_DIR -I$COMMON_DIR/include" ainr_bridge.h
# Both products in one unit, either order, product roots only: the shared guard.
alone "-I../ainr -I../aiaec" ainr.h aiaec.h
alone "-I../ainr -I../aiaec" aiaec.h ainr.h

# The whole set, stream_check.h included (it includes stream_run.h: the stream/common root).
ROOTS="-I../ainr -I../ainr/bridge -I../aiaec -I../aiaec/front -I. -I$COMMON_DIR -I$COMMON_DIR/include"
HDR="$OUT/public_headers_probe.h"
cat > "$HDR" <<'EOF'
#include "ainr.h"
#include "ainr_bridge.h"
#include "ainr_erb_file.h"
#include "aiaec.h"
#include "aiaec_front.h"
#include "stream_check.h"
EOF

mangled() { # $1 = nm -u output: 0 when it holds a C++-mangled symbol
    grep -Eq '(^|[ _])_Z[A-Za-z0-9_]+$' "$1"
}

base="$OUT/public_headers"
# shellcheck disable=SC2086
"$CC" -std=c99 $ROOTS -E -P "$HDR" > "$base.i"
names=$(grep -oE '(ainr|aiaec|stream)_[A-Za-z0-9_]+[[:space:]]*\(' "$base.i" | sed 's/[[:space:]]*($//' | sort -u)
[ -n "$names" ] || { echo "check-public-headers: no function found in the header set" >&2; exit 1; }
{
    printf '#include "%s"\n' "${HDR##*/}"   # beside the probe
    printf 'typedef void (*probe_fn)(void);\nprobe_fn probe_refs[] = {\n'
    for n in $names; do printf '    (probe_fn)&%s,\n' "$n"; done
    printf '    0\n};\n'
} > "$base.c"
cp "$base.c" "$base.cpp"
# shellcheck disable=SC2086
"$CC" -std=c99 -Wall -Wextra -Wpedantic -Werror $ROOTS -c "$base.c" -o "$base.c.o"
# shellcheck disable=SC2086
"$CXX" -std=c++11 -Wall -Wextra -Wpedantic -Werror $ROOTS -c "$base.cpp" -o "$base.cpp.o"
nm -u "$base.cpp.o" > "$base.cpp.all"
if mangled "$base.cpp.all"; then
    echo "check-public-headers: a mangled external reference (a declaration outside extern \"C\"):" >&2
    grep -E '_Z[A-Za-z0-9_]+$' "$base.cpp.all" >&2; exit 1
fi
# Only the header set's own names: the compilers may lower memset and the like differently.
nm -u "$base.c.o" | grep -E '(^|[ _])(ainr|aiaec|stream)_' | sort > "$base.c.u" || true
grep -E '(^|[ _])(ainr|aiaec|stream)_' "$base.cpp.all" | sort > "$base.cpp.u" || true
if [ ! -s "$base.c.u" ] || ! cmp -s "$base.c.u" "$base.cpp.u"; then
    echo "check-public-headers: the C and C++ objects reference different symbols" >&2
    diff "$base.c.u" "$base.cpp.u" >&2 || true; exit 1
fi
echo "check-public-headers: $(echo "$names" | wc -l | tr -d ' ') functions, C99 and C++11, $(wc -l < "$base.c.u" | tr -d ' ') external references, C linkage"

# Positive control: a declaration outside extern "C" is referenced mangled and the scan sees it.
printf 'int probe_outside_extern_c(void);\nint (*probe_ref)(void) = &probe_outside_extern_c;\n' > "$OUT/mangle_probe.cpp"
"$CXX" -std=c++11 -c "$OUT/mangle_probe.cpp" -o "$OUT/mangle_probe.o"
nm -u "$OUT/mangle_probe.o" > "$OUT/mangle_probe.u"
mangled "$OUT/mangle_probe.u" || { echo "check-public-headers: positive control not detected" >&2; exit 1; }
echo "check-public-headers: PASS"
