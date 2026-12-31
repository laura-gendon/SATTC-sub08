"""Free D: by cleaning C cold storage and moving gaussian train.npy files to C."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

COLD = Path(r"C:\NeuroBridge_cold")
GOUT = Path(r"D:\git\NeuroBridge\data\gaussian-noise_out")
TRAIN_DEST = COLD / "gaussian_train"


def free_gb(drive: str) -> float:
    return shutil.disk_usage(drive).free / 1e9


def main() -> None:
    print(f"start C={free_gb('C:/'):.1f}GB D={free_gb('D:/'):.1f}GB", flush=True)

    # 1) Delete uncompressed amp/phase on C (zip already in archives/)
    amp = COLD / "amplitude_phase_orignal_out"
    zip_amp = COLD / "archives" / "amplitude_phase_orignal_out.zip"
    if amp.is_dir() and zip_amp.is_file():
        print(f"DELETE uncompressed amp/phase (keep {zip_amp})", flush=True)
        shutil.rmtree(amp)
        print(f"  C free={free_gb('C:/'):.1f}GB", flush=True)
    elif amp.is_dir():
        print("WARN amp dir exists but zip missing; skip delete", flush=True)

    # 2) Move train.npy from completed subjects to C until C is nearly full
    TRAIN_DEST.mkdir(parents=True, exist_ok=True)
    subjects = ["sub-01", "sub-02", "sub-03"]  # have train
    moved = 0
    for sub in subjects:
        sub_src = GOUT / sub
        if not sub_src.is_dir():
            continue
        for band_dir in sorted(sub_src.iterdir()):
            if not band_dir.is_dir():
                continue
            src = band_dir / "train.npy"
            if not src.is_file():
                continue
            sz = src.stat().st_size / 1e9
            # leave ~1.5GB headroom on C
            if free_gb("C:/") < sz + 1.5:
                print(
                    f"STOP move: need {sz:.1f}GB, C free={free_gb('C:/'):.1f}GB",
                    flush=True,
                )
                print(f"moved {moved} train files", flush=True)
                print(
                    f"end C={free_gb('C:/'):.1f}GB D={free_gb('D:/'):.1f}GB",
                    flush=True,
                )
                return
            dst_dir = TRAIN_DEST / sub / band_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / "train.npy"
            print(f"MOVE {src} ({sz:.2f}GB) -> {dst}", flush=True)
            shutil.move(str(src), str(dst))
            moved += 1
            print(
                f"  C={free_gb('C:/'):.1f}GB D={free_gb('D:/'):.1f}GB",
                flush=True,
            )

    print(f"moved {moved} train files", flush=True)
    print(f"end C={free_gb('C:/'):.1f}GB D={free_gb('D:/'):.1f}GB", flush=True)


if __name__ == "__main__":
    main()
