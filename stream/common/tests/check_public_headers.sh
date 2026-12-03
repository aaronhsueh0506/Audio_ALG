#!/bin/sh
# Customer header set as released (docs/maintenance/models.md, "Customer header set"): the headers of INC (`make
# headers`: stream_run.h inlined into ainr.h, aiaec.h and stream_check.h, not shipped) preprocess like their sources,
# and compile as one C99 translation unit with -Wpedantic -Werror and as C++11 from INC alone (audiolib roots only for
# ainr_bridge.h), both DFN2 products; the source tree compiles the set with its own roots. Every ainr_ / aiaec_ /
# stream_ function the unit declares is referenced; the C++ object must reference the same external symbols as the C
# object, none mangled (header-only static functions have no linkage to keep). A positive control proves the mangling
# scan would fire.
# Usage: check_public_headers.sh CC CXX COMMON_DIR BUILD_DIR INC INLINED_SOURCE...   (run from stream/common; the
# probe includes every header of INC)
set -eu
CC=$1; CXX=$2; COMMON_DIR=$3; OUT=$4; INC=$5; shift 5
ROOTS="-I$INC -I$COMMON_DIR -I$COMMON_DIR/include"
mkdir -p "$OUT"
HDR="$OUT/public_headers_probe.h"
: > "$HDR"
for f in "$INC"/*.h; do printf '#include "%s"\n' "${f##*/}" >> "$HDR"; done

# No stream_run.h ships; each inlined header (the sources after INC) preprocesses like its source (blank lines aside).
[ ! -e "$INC/stream_run.h" ] || { echo "check-public-headers: $INC holds stream_run.h" >&2; exit 1; }
[ "$#" -ge 1 ] || { echo "check-public-headers: no inlined header named" >&2; exit 1; }
for src in "$@"; do
    rel="$INC/${src##*/}"
    "$CC" -std=c99 -E -P -I. "$src" -o "$OUT/source.i"
    "$CC" -std=c99 -E -P "$rel" -o "$OUT/release.i"
    sed '/^[[:space:]]*$/d' "$OUT/source.i" > "$OUT/source.t"
    sed '/^[[:space:]]*$/d' "$OUT/release.i" > "$OUT/release.t"
    cmp -s "$OUT/source.t" "$OUT/release.t" || { echo "check-public-headers: $rel differs from $src" >&2; exit 1; }
done

# The source tree compiles the same set with its documented roots (each header's directory and stream/common).
"$CC" -std=c99 -Wall -Wextra -Wpedantic -Werror -I../ainr -I../ainr/bridge -I../aiaec -I../aiaec/front -I. \
    -I"$COMMON_DIR" -I"$COMMON_DIR/include" -fsyntax-only -x c "$HDR"

# Without the bridge, the set needs no root but INC.
NO_AUDIOLIB="$OUT/public_headers_no_audiolib.c"
grep -v ainr_bridge.h "$HDR" > "$NO_AUDIOLIB"
"$CC" -std=c99 -Wall -Wextra -Wpedantic -Werror -I"$INC" -fsyntax-only "$NO_AUDIOLIB"
"$CXX" -x c++ -std=c++11 -Wall -Wextra -Wpedantic -Werror -I"$INC" -fsyntax-only "$NO_AUDIOLIB"

mangled() { # $1 = nm -u output: 0 when it holds a C++-mangled symbol
    grep -Eq '(^|[ _])_Z[A-Za-z0-9_]+$' "$1"
}

for variant in full mask_only; do
    def=""; [ "$variant" = mask_only ] && def="-DDFN2_MASK_ONLY"
    base="$OUT/public_headers_$variant"
    # shellcheck disable=SC2086
    "$CC" -std=c99 $def $ROOTS -E -P "$HDR" > "$base.i"
    names=$(grep -oE '(ainr|aiaec|stream)_[A-Za-z0-9_]+[[:space:]]*\(' "$base.i" | sed 's/[[:space:]]*($//' | sort -u)
    [ -n "$names" ] || { echo "check-public-headers: no function found in the header set" >&2; exit 1; }
    {
        printf '#include "%s"\n' "${HDR##*/}"   # beside the probe: no root but INC
        printf 'typedef void (*probe_fn)(void);\nprobe_fn probe_refs[] = {\n'
        for n in $names; do printf '    (probe_fn)&%s,\n' "$n"; done
        printf '    0\n};\n'
    } > "$base.c"
    cp "$base.c" "$base.cpp"
    # shellcheck disable=SC2086
    "$CC" -std=c99 -Wall -Wextra -Wpedantic -Werror $def $ROOTS -c "$base.c" -o "$base.c.o"
    # shellcheck disable=SC2086
    "$CXX" -std=c++11 -Wall -Wextra -Wpedantic -Werror $def $ROOTS -c "$base.cpp" -o "$base.cpp.o"
    nm -u "$base.cpp.o" > "$base.cpp.all"
    if mangled "$base.cpp.all"; then
        echo "check-public-headers: $variant: a mangled external reference (a declaration outside extern \"C\"):" >&2
        grep -E '_Z[A-Za-z0-9_]+$' "$base.cpp.all" >&2; exit 1
    fi
    # Only the header set's own names: the compilers may lower memset and the like differently.
    nm -u "$base.c.o" | grep -E '(^|[ _])(ainr|aiaec|stream)_' | sort > "$base.c.u" || true
    grep -E '(^|[ _])(ainr|aiaec|stream)_' "$base.cpp.all" | sort > "$base.cpp.u" || true
    if [ ! -s "$base.c.u" ] || ! cmp -s "$base.c.u" "$base.cpp.u"; then
        echo "check-public-headers: $variant: the C and C++ objects reference different symbols" >&2
        diff "$base.c.u" "$base.cpp.u" >&2 || true; exit 1
    fi
    echo "check-public-headers: $variant: $(echo "$names" | wc -l | tr -d ' ') functions, C99 and C++11, $(wc -l < "$base.c.u" | tr -d ' ') external references, C linkage"
done

# Positive control: a declaration outside extern "C" is referenced mangled and the scan sees it.
printf 'int probe_outside_extern_c(void);\nint (*probe_ref)(void) = &probe_outside_extern_c;\n' > "$OUT/mangle_probe.cpp"
"$CXX" -std=c++11 -c "$OUT/mangle_probe.cpp" -o "$OUT/mangle_probe.o"
nm -u "$OUT/mangle_probe.o" > "$OUT/mangle_probe.u"
mangled "$OUT/mangle_probe.u" || { echo "check-public-headers: positive control not detected" >&2; exit 1; }
echo "check-public-headers: PASS"
