#!/usr/bin/env python3
"""Seal all real public raw data files in _WORK/01_raw_data/ into SHA256SUMS.txt == raw_data_sha256.json (1:1 exact)."""
import hashlib
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
VER_DIR = BASE_DIR / "_WORK" / "06_verification"
VER_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", ".DS_Store")
    )
    lines = []
    meta = {"sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {}}
    tot_bytes = 0
    for p in files:
        rel = str(p.relative_to(RAW_DIR))
        h = sha256_file(p)
        sz = p.stat().st_size
        tot_bytes += sz
        lines.append(f"{h}  {rel}")
        meta["files"][rel] = {"sha256": h, "bytes": sz}
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SEALED] {len(files)} raw data files ({tot_bytes / 1e6:.2f} MB) in SHA256SUMS.txt == raw_data_sha256.json")


if __name__ == "__main__":
    main()
