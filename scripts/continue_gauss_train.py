"""Continue gaussian-noise train splits for subjects missing train.npy.

Per subject (disk-tight):
  1) extract train amp/phase
  2) gaussian replace train for 7 bands
  3) delete that subject's amp/phase to free space
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AMP_ROOT = os.path.join(_REPO, "data", "amplitude&phase(orignal)_out")
GOUT = os.path.join(_REPO, "data", "gaussian-noise_out")
SUBS = [4, 5, 6, 7, 9, 10, 8]  # 01-03 train already done earlier (may live on C / deleted from D)


def free_gb(drive: str = "D:/") -> float:
    return shutil.disk_usage(drive).free / 1e9


def train_done(sub_id: int) -> bool:
    sub = f"sub-{sub_id:02d}"
    root = os.path.join(GOUT, sub)
    if not os.path.isdir(root):
        return False
    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "low_gamma",
        "gamma",
        "high_gamma",
    ]
    return all(os.path.isfile(os.path.join(root, b, "train.npy")) for b in bands)


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=_REPO)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main() -> None:
    py = sys.executable
    print(f"start D free={free_gb():.1f}GB", flush=True)
    for sid in SUBS:
        sub = f"sub-{sid:02d}"
        if train_done(sid):
            print(f"SKIP {sub}: train already complete", flush=True)
            continue
        if free_gb() < 28:
            print(
                f"LOW DISK ({free_gb():.1f}GB < 28GB), stop before {sub}",
                flush=True,
            )
            raise SystemExit(2)

        print(f"\n########## {sub} train ##########", flush=True)
        run(
            [
                py,
                "-u",
                os.path.join("data", "amplitude&phase(orignal)"),
                "--sub_id",
                str(sid),
                "--splits",
                "train",
                "--chunk_size",
                "100",
            ]
        )
        print(f"after amp free={free_gb():.1f}GB", flush=True)

        run(
            [
                py,
                "-u",
                os.path.join("data", "gaussian-noise"),
                "--sub_id",
                str(sid),
                "--seed",
                "42",
                "--splits",
                "train",
                "--chunk_size",
                "100",
            ]
        )
        print(f"after gauss free={free_gb():.1f}GB", flush=True)

        amp_sub = os.path.join(AMP_ROOT, sub)
        if os.path.isdir(amp_sub):
            shutil.rmtree(amp_sub)
            print(f"deleted {amp_sub}", flush=True)
        print(f"end {sub} free={free_gb():.1f}GB", flush=True)

    print("\nALL REQUESTED TRAIN SPLITS DONE", flush=True)
    print(f"final D free={free_gb():.1f}GB", flush=True)


if __name__ == "__main__":
    main()
