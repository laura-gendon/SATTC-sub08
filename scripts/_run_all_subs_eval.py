"""Download missing seed42 ckpts if needed, then eval ori/zero/noise for sub-01..10."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import time
import urllib.request

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_ROOT = r"C:\NeuroBridge_cold\git_misc\2026BMI-upload\results\intra-subjects-seed42"
MEDIA = (
    "https://media.githubusercontent.com/media/junmoxiao-cloud/2026BMI-/"
    "main/results/intra-subjects-seed42"
)
EXPECTED = 77464705
PY = r"D:\Anaconda\envs\neurobridge\python.exe"
SUMMARY = os.path.join(
    _REPO, "data", "acc_ori_zero_noise_results", "all_subs_ori_zero_noise_summary.csv"
)
COMPACT = os.path.join(
    _REPO, "data", "acc_ori_zero_noise_results", "all_subs_original_vs_zero_top1.csv"
)


def is_real_ckpt(path: str) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) < 1_000_000:
        return False
    with open(path, "rb") as f:
        return not f.read(80).startswith(b"version https://git-lfs")


def download_one(sub_id: int, retries: int = 10) -> bool:
    sub = f"sub-{sub_id:02d}-seed42"
    out = os.path.join(CKPT_ROOT, sub, "checkpoint_test_best.pth")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if is_real_ckpt(out) and os.path.getsize(out) == EXPECTED:
        print(f"SKIP DL {sub} already OK", flush=True)
        return True
    url = f"{MEDIA}/{sub}/checkpoint_test_best.pth"
    tmp = out + ".partial"
    chunk = 1 << 20
    print(f"DL {sub}", flush=True)
    for attempt in range(1, retries + 1):
        try:
            start = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
            if start >= EXPECTED:
                os.replace(tmp, out)
                return True
            req = urllib.request.Request(url)
            if start > 0:
                req.add_header("Range", f"bytes={start}-")
            print(f"  attempt {attempt} resume={start}", flush=True)
            with urllib.request.urlopen(req, timeout=180) as r:
                code = getattr(r, "status", None) or r.getcode()
                mode = "ab"
                if start > 0 and code == 200:
                    print("  server ignored Range, restart", flush=True)
                    mode = "wb"
                    start = 0
                with open(tmp, mode) as f:
                    while True:
                        buf = r.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
            sz = os.path.getsize(tmp)
            if sz != EXPECTED:
                print(f"  size mismatch {sz}/{EXPECTED}", flush=True)
                time.sleep(min(30, 2 * attempt))
                continue
            os.replace(tmp, out)
            print(f"  OK {sz}", flush=True)
            return True
        except Exception as e:
            print(f"  FAIL attempt {attempt}: {e}", flush=True)
            time.sleep(min(30, 2 * attempt))
    return False


def resolve_ckpt(sid: int) -> str | None:
    ckpt = os.path.join(CKPT_ROOT, f"sub-{sid:02d}-seed42", "checkpoint_test_best.pth")
    if is_real_ckpt(ckpt):
        return ckpt
    if sid == 8:
        alt = os.path.join(_REPO, "data", "intra-subjects_sub-08_checkpoint_last.pth")
        if is_real_ckpt(alt):
            print(f"sub-08 fallback: {alt}", flush=True)
            return alt
    return None


def eval_one(sid: int, ckpt: str) -> bool:
    staging = os.path.join(_REPO, "data", "acc_ori_zero_noise_staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    cmd = [
        PY,
        "-u",
        os.path.join("data", "acc_ori_zero_noise"),
        "--sub_id",
        str(sid),
        "--seed",
        "42",
        "--checkpoint_path",
        ckpt,
        "--device",
        "cpu",
        "--staging_dir",
        staging,
    ]
    print("\n========", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": _REPO}
    r = subprocess.run(cmd, cwd=_REPO, env=env)
    csv_path = os.path.join(
        _REPO, "data", "acc_ori_zero_noise_results", f"sub-{sid:02d}_ori_zero_noise_acc.csv"
    )
    ok = r.returncode == 0 and os.path.isfile(csv_path)
    print(f"exit sub-{sid:02d}={r.returncode} csv={ok}", flush=True)
    return ok


def write_summaries() -> None:
    rows_all: list[dict] = []
    for sid in range(1, 11):
        csv_path = os.path.join(
            _REPO,
            "data",
            "acc_ori_zero_noise_results",
            f"sub-{sid:02d}_ori_zero_noise_acc.csv",
        )
        if not os.path.isfile(csv_path):
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["sub_id"] = f"{sid:02d}"
                rows_all.append(row)
    if not rows_all:
        print("No per-sub CSVs to summarize", flush=True)
        return
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    fields = ["sub_id"] + [k for k in rows_all[0] if k != "sub_id"]
    with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_all)
    print(f"Saved summary: {SUMMARY}", flush=True)

    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "low_gamma",
        "gamma",
        "high_gamma",
    ]
    with open(COMPACT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sub_id", "original_top1"] + [f"zero_{b}_top1" for b in bands])
        for sid in range(1, 11):
            sub_rows = [r for r in rows_all if r["sub_id"] == f"{sid:02d}"]
            if not sub_rows:
                continue
            ori = next((r for r in sub_rows if r["condition"] == "original"), None)
            if ori is None:
                continue
            line = [f"{sid:02d}", ori["top1"]]
            for b in bands:
                zr = next((r for r in sub_rows if r["condition"] == f"zero_{b}"), None)
                line.append(zr["top1"] if zr else "")
            w.writerow(line)
    print(f"Saved compact: {COMPACT}", flush=True)


def main() -> None:
    if not os.path.isfile(PY):
        raise SystemExit(f"missing python: {PY}")

    # Prefer fresh seed42 for 04/06/08; continue even if some fail.
    for sid in (4, 6, 8):
        download_one(sid)

    # Eval all subjects that have a usable ckpt; skip sub-01 if csv already exists
    # unless FORCE=1.
    force = os.environ.get("FORCE", "0") == "1"
    for sid in range(1, 11):
        out_csv = os.path.join(
            _REPO,
            "data",
            "acc_ori_zero_noise_results",
            f"sub-{sid:02d}_ori_zero_noise_acc.csv",
        )
        if sid == 1 and os.path.isfile(out_csv) and not force:
            print("SKIP eval sub-01 (existing csv)", flush=True)
            continue
        ckpt = resolve_ckpt(sid)
        if ckpt is None:
            print(f"SKIP eval sub-{sid:02d}: no real checkpoint", flush=True)
            continue
        eval_one(sid, ckpt)

    write_summaries()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
