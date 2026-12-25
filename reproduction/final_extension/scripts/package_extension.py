#!/usr/bin/env python3
"""Create and verify a CPU-only final extension archive; never includes models/data."""
import argparse
import csv
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[3]
    package_root = root / "reproduction/final_extension"
    out = root / "ARC_FINAL_EXTENSION_PACKAGE.zip"
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-status", default="Not supplied; see delivery response")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if out.exists() and not args.overwrite:
        ap.error(f"Refusing to overwrite {out}; pass --overwrite explicitly")

    files = []
    for p in sorted(package_root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        files.append(p)
    root_readme = root / "README.md"
    files.append(root_readme)
    rows = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        rows.append((rel, p.stat().st_size, sha256(p)))
    content = io.StringIO(newline="")
    writer = csv.writer(content)
    writer.writerow(("path", "size_bytes", "sha256"))
    writer.writerows(rows)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        commit = "unavailable"
    record = (
        "ARC final extension delivery record\n"
        f"Repository: https://github.com/zwrsjtu/ARC-SSIM.git\n"
        f"Local commit at package creation: {commit}\n"
        f"Push status: {args.push_status}\n"
        "Contents: Stage 3-only Playroom 30k results, logs, configs, source patch, scripts, selected unchanged render PNGs and report.\n"
        "Excluded: datasets, model PLYs/checkpoints, conda/CUDA environments and Stage 4 artifacts.\n"
        "Post-processing/packaging is CPU-only.\n"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("ARC_FINAL_EXTENSION_PACKAGE/delivery_record.txt", record)
        zf.writestr("ARC_FINAL_EXTENSION_PACKAGE/PACKAGE_CONTENTS.csv", content.getvalue())
        for p, (rel, _, _) in zip(files, rows):
            zf.write(p, f"ARC_FINAL_EXTENSION_PACKAGE/{rel}")
    with zipfile.ZipFile(out) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC validation failed at {bad}")
        count = len(zf.infolist())
    digest = sha256(out)
    out.with_suffix(out.suffix + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="ascii")
    print(f"archive={out}")
    print(f"size_bytes={out.stat().st_size}")
    print(f"zip_file_count={count}")
    print(f"crc_test=passed")
    print(f"sha256={digest}")


if __name__ == "__main__":
    main()
