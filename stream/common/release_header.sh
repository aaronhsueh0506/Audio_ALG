#!/bin/sh
# Release form of a customer header: writes $1 to stdout with its one `#include "stream_run.h"` line replaced by the
# text of $2, so the customer needs no stream_run.h (its include guard keeps several such headers in one unit legal).
# Fails unless $2 is a non-empty file and the line occurs exactly once.
# Usage: release_header.sh HEADER STREAM_RUN_H > OUT
set -eu
[ -s "$2" ] || { echo "release_header: cannot read $2" >&2; exit 1; }
awk -v run="$2" -v hdr="$1" '
/^#include "stream_run\.h"/ { n++; while ((getline line < run) > 0) print line; close(run); next }
{ print }
END { if (n != 1) { print "release_header: " hdr ": " n " stream_run.h includes, expected 1" > "/dev/stderr"; exit 1 } }
' "$1"
