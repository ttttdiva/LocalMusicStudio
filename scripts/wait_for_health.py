#!/usr/bin/env python3
"""Poll /api/health until the backend is ready."""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request


def wait_for_health(url: str, *, timeout: float = 60.0, interval: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(interval)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Health endpoint URL, e.g. http://127.0.0.1:8000/api/health")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    if wait_for_health(args.url, timeout=args.timeout, interval=args.interval):
        print(f"[ready] {args.url}")
        return 0
    print(f"[ERROR] Backend did not become ready within {args.timeout:.0f}s: {args.url}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
