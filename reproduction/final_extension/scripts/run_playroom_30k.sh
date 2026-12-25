#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
for method in baseline arc combined; do
  "$ROOT/reproduction/final_extension/scripts/run_long_one.sh" "$method"
done
