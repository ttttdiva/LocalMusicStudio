#!/usr/bin/env python3
"""Download pinned official inference files with resumable HTTP and SHA256 checks."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.composition.contracts import REVISIONS
from backend.engines.yue2 import models_root

def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""): value.update(block)
    return value.hexdigest()

def download_model(name, destination):
    revision = REVISIONS[name]
    with urllib.request.urlopen(f"https://huggingface.co/api/models/m-a-p/{name}/revision/{revision}?blobs=true", timeout=60) as response:
        info = json.load(response)
    files = [item for item in info["siblings"] if not item["rfilename"].startswith(("assets/", "render_assets/", ".")) and not item["rfilename"].endswith(".whl")]
    root = destination / name
    root.mkdir(parents=True, exist_ok=True)
    receipt = {"repository": f"m-a-p/{name}", "revision": revision, "files": {}}
    def fetch(item):
        relative = item["rfilename"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()): raise ValueError("Unsafe repository path")
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = item.get("lfs", {}).get("sha256")
        size = item["size"]
        if path.is_file() and path.stat().st_size == size and (not expected or digest(path) == expected):
            return relative, {"size": size, "sha256": digest(path)}
        partial = path.with_name(path.name + ".partial")
        url = f"https://huggingface.co/m-a-p/{name}/resolve/{revision}/{relative}"
        for attempt in range(5):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > size: raise ValueError(f"Oversize partial file: {partial}")
                if offset < size:
                    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        resumed = offset and response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                        if offset and response.status == 206 and not resumed: raise ValueError("Invalid HTTP resume range")
                        with partial.open("ab" if resumed else "wb") as handle:
                            while block := response.read(4 * 1024 * 1024): handle.write(block)
                if partial.stat().st_size != size: raise ValueError(f"Incomplete download: {name}/{relative}")
                actual = digest(partial)
                if expected and actual != expected: raise ValueError(f"SHA256 mismatch: {name}/{relative}")
                os.replace(partial, path)
                print(f"Verified {name}/{relative} ({size:,} bytes)", flush=True)
                return relative, {"size": size, "sha256": actual}
            except Exception:
                if attempt == 4: raise
                time.sleep(2 + attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipt["files"] = dict(pool.map(fetch, files))
    temporary = root / "lms-receipt.partial"
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(temporary, root / "lms-receipt.json")
    print(f"Complete: {root}", flush=True)

def check_model(name, destination):
    root = destination / name
    receipt = json.loads((root / "lms-receipt.json").read_text(encoding="utf-8"))
    if receipt["revision"] != REVISIONS[name]: raise ValueError(f"Unexpected revision: {name}")
    for filename, expected in receipt["files"].items():
        path = (root / filename).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or path.stat().st_size != expected["size"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Missing or altered file: {name}/{filename}")
    print(f"Verified installed files: {name}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=models_root())
    parser.add_argument("--models", nargs="+", choices=list(REVISIONS), default=list(REVISIONS))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: (check_model if args.check else download_model)(name, args.local_dir), args.models))

if __name__ == "__main__": main()
