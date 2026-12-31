"""Download a single checkpoint (streaming). Usage: python _download_one_ckpt.py <url> <dst>"""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: _download_one_ckpt.py <url> <dst>", file=sys.stderr)
        return 2
    url, dst_s = sys.argv[1], sys.argv[2]
    dst = Path(dst_s)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        with dst.open("rb") as f:
            if not f.read(80).startswith(b"version https://git-lfs"):
                print(f"SKIP {dst} ({dst.stat().st_size/1e6:.1f}MB)", flush=True)
                return 0
    tmp = dst.with_suffix(dst.suffix + ".part")
    resume = tmp.stat().st_size if tmp.is_file() else 0
    print(f"GET {url}", flush=True)
    headers = {"User-Agent": "NeuroBridge/seed9999"}
    if resume:
        headers["Range"] = f"bytes={resume}-"
        print(f"resume from {resume/1e6:.1f}MB", flush=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=1800) as resp:
        code = getattr(resp, "status", None) or resp.getcode()
        mode = "ab" if resume else "wb"
        if resume and code == 200:
            print("server ignored Range, restart from 0", flush=True)
            mode = "wb"
        with tmp.open(mode) as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
    if tmp.stat().st_size < 1_000_000:
        tmp.unlink(missing_ok=True)
        print("FAIL: too small", flush=True)
        return 1
    tmp.replace(dst)
    print(f"OK {dst} ({dst.stat().st_size/1e6:.1f}MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
