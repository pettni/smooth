#!/usr/bin/env bash
# Estimate heap calls per operation with glibc memusage, outside the timing run.
set -euo pipefail
export LC_ALL=C
exe=${1:?usage: allocations.sh path/to/smooth_benchmarks [case]}

heap_calls() {
  memusage --no-timer "$exe" "$1" "$2" 2>&1 >/dev/null |
    awk '{ gsub(/\033\[[0-9;]*m/, "") }
         $1 ~ /^(malloc|calloc|realloc)\|/ && $2 ~ /^[0-9]+$/ { total += $2; rows++ }
         END { if (rows != 3) exit 1; print total }'
}

cases=${2:-$("$exe" --list)}
while IFS= read -r name; do
  # One extra full cycle of inputs. Startup and correctness checks cancel.
  first=$(heap_calls "$name" 64) && second=$(heap_calls "$name" 128) || {
    echo "Cannot profile $name. Check the case and glibc memusage." >&2
    exit 1
  }
  awk -v name="$name" -v delta="$((second - first))" 'BEGIN { print name, delta / 64, "heap calls/op" }'
done <<< "$cases"
