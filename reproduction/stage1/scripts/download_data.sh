#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets}"
URL="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
ARCHIVE="$DATA_ROOT/tandt_db.zip"
DEST="$DATA_ROOT/tandt_db"
mkdir -p "$DATA_ROOT"
if [[ -d "$DEST" ]] && find "$DEST" -type f -name cameras.bin -print -quit | grep -q .; then
  echo "Dataset already extracted and COLMAP data found: $DEST"
else
  if [[ ! -f "$ARCHIVE" ]] || ! unzip -tq "$ARCHIVE" >/dev/null 2>&1; then
    echo "Downloading $URL (resume/retry enabled)"
    wget -c --tries=12 --timeout=30 --waitretry=5 --retry-connrefused -O "$ARCHIVE.part" "$URL"
    mv "$ARCHIVE.part" "$ARCHIVE"
  fi
  unzip -t "$ARCHIVE" | tail -2
  mkdir -p "$DEST"
  unzip -q -n "$ARCHIVE" -d "$DEST"
fi
printf 'Archive: %s\n' "$ARCHIVE"
du -h "$ARCHIVE"
printf 'Extracted root: %s\n' "$DEST"
find "$DEST" -type f \( -name cameras.bin -o -name cameras.txt \) -print
for scene in Playroom DrJohnson; do
  path="$(find "$DEST" -type d -iname "$scene" -print -quit)"
  if [[ -n "$path" ]]; then
    echo "SCENE $scene=$path"
    for f in images cameras points3D; do
      found=0
      for ext in bin txt; do [[ -f "$path/sparse/0/$f.$ext" ]] && { echo "  $path/sparse/0/$f.$ext"; found=1; }; done
      [[ "$found" -eq 1 ]] || echo "  MISSING sparse/0/$f.{bin,txt}"
    done
    find "$path" -maxdepth 2 -type d -name images -exec sh -c 'echo "  image_count=$(find "$1" -type f | wc -l) dir=$1"' sh {} \;
  else
    echo "SCENE $scene=NOT_FOUND"
  fi
done
