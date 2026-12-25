#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
for group in A B C D; do
  "$ROOT/reproduction/stage3/scripts/run_factorial_one.sh" "$group" smoke 100
done
