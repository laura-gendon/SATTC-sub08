"""Delete leftover gaussian train.npy on D for subjects whose train was (partially) moved to C."""

from __future__ import annotations

import shutil
from pathlib import Path

G = Path(r"D:\git\NeuroBridge\data\gaussian-noise_out")
SUBS = ["sub-01", "sub-02", "sub-03"]


def main() -> None:
    freed = 0
    for sub in SUBS:
        sp = G / sub
        if not sp.is_dir():
            continue
        for b in sp.iterdir():
            if not b.is_dir():
                continue
            tr = b / "train.npy"
            if tr.is_file():
                sz = tr.stat().st_size
                tr.unlink()
                freed += sz
                print(f"DEL {tr} {sz/1e9:.2f}GB", flush=True)
    print(f"freed={freed/1e9:.1f}GB", flush=True)
    print(f"D={shutil.disk_usage('D:/').free/1e9:.1f}GB", flush=True)
    print(f"C={shutil.disk_usage('C:/').free/1e9:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
