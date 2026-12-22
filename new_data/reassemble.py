#!/usr/bin/env python3
"""Reassemble the 6 metaproteomics .raw files from GitHub Release split parts.

Usage:
    python reassemble.py --parts-dir ./release_parts --out-dir ./restored_raw

Requirements: Python 3.8+ (standard library only).
"""
import argparse
import hashlib
import json
import os
import sys

BLOCK = 8 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts-dir", default=".", help="Folder containing downloaded *.partNN files")
    ap.add_argument("--out-dir", default=".", help="Folder to write restored .raw files")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "file_manifest.json"))
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    failed = []
    for item in manifest["files"]:
        parts = item["parts"]
        name = item["original_file"]
        expected_size = item["original_size"]
        expected_md5 = item["original_md5"]
        paths = [os.path.join(args.parts_dir, p["file"]) for p in parts]
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            print(f"[SKIP] {name}: missing parts: {', '.join(os.path.basename(m) for m in missing)}")
            failed.append(name)
            continue
        for p, meta in zip(paths, parts):
            if os.path.getsize(p) != meta["size"]:
                print(f"[FAIL] {name}: size mismatch for {os.path.basename(p)}")
                failed.append(name)
                break
        else:
            out_path = os.path.join(args.out_dir, name)
            md5 = hashlib.md5()
            with open(out_path, "wb") as out:
                for p in paths:
                    with open(p, "rb") as inp:
                        while True:
                            buf = inp.read(BLOCK)
                            if not buf:
                                break
                            out.write(buf)
                            md5.update(buf)
            actual_size = os.path.getsize(out_path)
            actual_md5 = md5.hexdigest()
            ok = (actual_size == expected_size and actual_md5 == expected_md5)
            print(f"[{'OK' if ok else 'FAIL'}] {name}: size={actual_size} md5={actual_md5}")
            if not ok:
                failed.append(name)

    print("\nAll 6 files restored successfully." if not failed else f"\nFailed/incomplete: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
