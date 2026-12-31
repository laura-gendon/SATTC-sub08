"""Validate SATTC retrieval calibration on band-processed sub-08 EEG.

Pipeline:
  1. Load sub-08 test EEG processed by the previous band-ablation pipeline:
       - band removed (rFFT zero band -> irFFT), data/things_eeg/sub-08-zero-bands/
       - band removed + phase/amplitude-matched Gaussian noise injected,
         data/gaussian-noise_out{_seed*}/
  2. Feed the (trial-averaged) EEG into the frozen SATTC EEG encoder loaded from
     the provided checkpoint (sub-08_final.pth).
  3. Evaluate 200-way image retrieval with the official SATTC framework code
     (imported from the SATTC-CVPR2026 repo) before and after SATTC calibration:
       - atm          : original ATM (raw dot product, no whitening, no calibration)
       - std          : standardized baseline = cosine + L2 + candidate whitening
                        (paper's "before SATTC" reference)
       - saw          : std + subject-adaptive whitening
       - csls         : std + SAW + adaptive CSLS
       - sattc        : full SATTC defaults (SAW + Ada-CSLS + structural PoE),
                        i.e. the official "after SATTC" configuration
       - sattc_diag   : full SATTC with --saw_diag
       - nosaw_sattc  : full SATTC with --no_saw

Usage (from repo root):
  python scripts/eval_sattc_band_sub08.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import types

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
BAND_FOLDER = {
    "delta": "delta",
    "theta": "theta",
    "alpha": "alpha",
    "beta": "beta",
    "low_gamma": "low-gamma",
    "gamma": "gamma",
    "high_gamma": "high-gamma",
}
NOISE_ROOTS = {
    1234: os.path.join(REPO_ROOT, "data", "gaussian-noise_out"),
    2025: os.path.join(REPO_ROOT, "data", "gaussian-noise_out_seed2025"),
    3407: os.path.join(REPO_ROOT, "data", "gaussian-noise_out_seed3407"),
    9999: os.path.join(REPO_ROOT, "data", "gaussian-noise_out_seed9999"),
}


def _stub_wandb():
    if "wandb" in sys.modules:
        return
    mod = types.ModuleType("wandb")
    for fn in ("init", "log", "finish", "watch", "save"):
        setattr(mod, fn, lambda *a, **k: None)
    mod.config = {}
    mod.Summary = dict
    sys.modules["wandb"] = mod


def load_sattc_module(sattc_retrieval_dir):
    _stub_wandb()
    if sattc_retrieval_dir not in sys.path:
        sys.path.insert(0, sattc_retrieval_dir)
    import run_sattc_loso as sat  # noqa: E402

    return sat


def build_model(sat, ckpt_path, num_subjects=9, device="cpu"):
    model = sat.SATTC(
        num_channels=63,
        sequence_length=250,
        num_subjects=num_subjects,
        num_latents=1024,
        encoder_choice="sattc",
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, missing, unexpected


def make_config(variant, sat, train_img_features=None):
    """Reproduce the CLI defaults of SATTC run_sattc_loso.py."""
    cfg = types.SimpleNamespace()
    defaults = dict(
        # similarity / temperature
        sim="cos",
        temp=1.0,
        global_align_auto=True,
        # global candidate/text whitening (auto stats from training candidates)
        global_auto_whiten=True,
        global_whiten_auto_shrink=0.5,
        global_whiten_auto_diag=False,
        global_img_whiten_stats=None,
        global_text_whiten_stats=None,
        global_temp_scale=1.0,
        global_temp_bias=0.0,
        logits_zscore_path=None,
        logits_zscore_mean=None,
        logits_zscore_std=None,
        logits_auto_center=True,
        logits_auto_scale=True,
        # SAW
        use_saw=True,
        saw_shrink=0.6,
        saw_diag=False,
        # CSLS / Ada-CSLS
        use_csls=True,
        use_ada_csls=True,
        csls_k=12,
        csls_kmin=5,
        csls_kmax=20,
        csls_alpha=1.0,
        csls_m=10,
        csls_k_side=12,
        csls_col_alpha=1.2,
        csls_col_m=20,
        csls_col_kmin=8,
        csls_col_kmax=24,
        # structural expert + PoE
        pre_csls_row_safe_k=35,
        pre_csls_col_safe_k=35,
        pre_csls_row_topL=5,
        pre_csls_case2_tau_ratio=0.5,
        pre_csls_case2_col_penalty=0.5,
        pre_csls_case5_hub_high_quantile=0.85,
        pre_csls_case5_hub_mid_quantile=0.70,
        pre_csls_bg_penalty=0.3,
        pre_csls_case6_penalty_high=0.5,
        pre_csls_case6_penalty_mid=0.25,
        enable_poe=True,
        poe_beta=1.9,
        poe_lambda_pen=None,
        poe_lambda_bonus=None,
        # eval bookkeeping
        test_subject_ids="target",
        train_subject_ids="spoof",
        subject_dropout_p=0.0,
        stage="final",
        exp_id="",
        enable_mnn_precheck=False,
        diag_dump_dir=None,
        diag_dump_keep_post=False,
    )
    for k, v in defaults.items():
        setattr(cfg, k, v)

    if variant == "atm":
        # original ATM: unnormalized dot products, no whitening, no calibration
        cfg.sim = "dot"
        cfg.global_align_auto = False
        cfg.global_auto_whiten = False
        cfg.logits_auto_center = False
        cfg.logits_auto_scale = False
        cfg.use_saw = False
        cfg.use_csls = False
        cfg.use_ada_csls = False
        cfg.enable_poe = False
    elif variant == "std":
        # standardized baseline ("before SATTC"): cosine + L2 + candidate whitening
        cfg.use_saw = False
        cfg.use_csls = False
        cfg.use_ada_csls = False
        cfg.enable_poe = False
    elif variant == "saw":
        cfg.use_csls = False
        cfg.use_ada_csls = False
        cfg.enable_poe = False
    elif variant == "saw_diag":
        cfg.saw_diag = True
        cfg.use_csls = False
        cfg.use_ada_csls = False
        cfg.enable_poe = False
    elif variant == "csls":
        cfg.use_ada_csls = True
        cfg.enable_poe = False
    elif variant == "csls_fixed":
        cfg.use_ada_csls = False
        cfg.enable_poe = False
    elif variant == "nosaw_sattc":
        cfg.use_saw = False
        cfg.enable_poe = True
    elif variant == "sattc_diag":
        cfg.saw_diag = True
    elif variant == "sattc":
        pass
    else:
        raise ValueError(f"unknown variant {variant}")

    if cfg.global_auto_whiten and train_img_features is not None:
        # candidate whitening (CW) statistics estimated once from training candidates,
        # mirroring what run_sattc_loso.py caches during train_model()
        cfg._cache_auto_whiten_img = sat._build_whitening_state_from_features(
            train_img_features.to("cpu", torch.float32),
            shrink=cfg.global_whiten_auto_shrink,
            diag=cfg.global_whiten_auto_diag,
        )
    cfg._cache_auto_whiten_text = None
    return cfg


class AveragedTestDataset(Dataset):
    """200-way test queries (one per object class, SATTC protocol)."""

    def __init__(self, eeg, labels, img_features):
        self.eeg = eeg.to(torch.float32)
        self.labels = labels.to(torch.long)
        self.img = img_features.to(torch.float32)
        assert self.eeg.shape[0] == self.labels.shape[0]

    def __len__(self):
        return self.eeg.shape[0]

    def __getitem__(self, idx):
        label = self.labels[idx]
        feat = self.img[label]
        # text features are unused for retrieval accuracy; mirror image features
        return (
            self.eeg[idx],
            label,
            "",
            feat,
            "",
            feat,
        )


def load_test_eeg(path, protocol):
    """(200, 1, 80, 63, 250) -> tensor of queries + labels.

    protocol='avg_trials': average the 80 repetitions -> (200, 63, 250)
    protocol='per_trial' : keep every repetition      -> (16000, 63, 250)
    """
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 5:
        assert arr.shape[:3] == (200, 1, 80), arr.shape
        arr = arr[:, 0]  # (200, 80, 63, 250)
    elif arr.ndim != 4 or arr.shape[:2] != (200, 80):
        raise ValueError(f"unexpected EEG shape {arr.shape} in {path}")
    if protocol == "avg_trials":
        out = np.empty((200, arr.shape[2], arr.shape[3]), dtype=np.float32)
        for i in range(200):
            out[i] = np.asarray(arr[i]).mean(axis=0)
        labels = np.arange(200, dtype=np.int64)
    elif protocol == "per_trial":
        out = np.ascontiguousarray(arr.reshape(200 * 80, arr.shape[2], arr.shape[3]), dtype=np.float32)
        labels = np.repeat(np.arange(200, dtype=np.int64), 80)
    else:
        raise ValueError(f"unknown protocol {protocol}")
    return torch.from_numpy(out), torch.from_numpy(labels)


def run_eval(sat, model, eeg, labels, img_features, config, device, sub_name):
    ds = AveragedTestDataset(eeg, labels, img_features)
    loader = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=0)
    _, results, debug = sat.evaluate_model(
        sub=sub_name,
        eeg_model=model,
        dataloader=loader,
        device=device,
        text_features_all=img_features.clone(),
        img_features_all=img_features.clone(),
        k_values=[200],
        config=config,
    )
    m = results[200]
    top1 = None if m["top1"] is None else float(m["top1"]) * 100.0
    top5 = None if m["top5"] is None else float(m["top5"]) * 100.0
    return top1, top5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default=r"C:\Users\30985\Documents\xwechat_files\wxid_8gfy3rbv6kqm22_0a0a\msg\file\2026-12\sub-08_final.pth",
    )
    parser.add_argument("--sattc_dir", default=r"D:\git\SATTC-CVPR2026-main\Retrieval")
    parser.add_argument("--sub_id", type=int, default=8)
    parser.add_argument("--num_subjects", type=int, default=9)
    parser.add_argument("--sub_name", default="sub-08", help="name passed to evaluate_model (subject id = trailing digits)")
    parser.add_argument("--img_feature_dir", default=os.path.join(REPO_ROOT, "data", "things_eeg", "image_feature", "ViT-H-14"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["atm", "std", "saw", "csls", "sattc", "sattc_diag", "nosaw_sattc"],
        help="atm=raw dot product; std=cosine+L2+candidate whitening (before SATTC); "
        "saw=std+SAW; csls=std+SAW+Ada-CSLS; sattc=full SATTC defaults (after SATTC); "
        "sattc_diag=full SATTC with --saw_diag; nosaw_sattc=full SATTC with --no_saw",
    )
    parser.add_argument("--noise_seeds", nargs="+", type=int, default=[1234, 2025, 3407, 9999])
    parser.add_argument(
        "--protocol",
        choices=["avg_trials", "per_trial"],
        default="avg_trials",
        help="avg_trials: average 80 repetitions -> 200 queries (SATTC public repo default); "
        "per_trial: all 80 repetitions as separate queries -> 16000 queries",
    )
    parser.add_argument("--only", default=None, help="comma separated condition names; default all")
    parser.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "results", "sattc_band_sub08"))
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    sat = load_sattc_module(args.sattc_dir)
    model, _, _ = build_model(sat, args.ckpt, num_subjects=args.num_subjects, device=args.device)
    print(f"[Model] loaded checkpoint: {args.ckpt}")

    img_train = torch.from_numpy(
        np.load(os.path.join(args.img_feature_dir, "image_train.npy")).reshape(-1, 1024).astype(np.float32)
    )
    img_test = torch.from_numpy(
        np.load(os.path.join(args.img_feature_dir, "image_test.npy")).reshape(200, 1024).astype(np.float32)
    )
    print(f"[Data] image_train {tuple(img_train.shape)} | image_test {tuple(img_test.shape)}")

    sub_tag = f"sub-{args.sub_id:02d}"
    conditions = [("original", os.path.join(REPO_ROOT, "data", "things_eeg", "preprocessed_eeg", sub_tag, "test.npy"))]
    for band in BANDS:
        zero_path = os.path.join(
            REPO_ROOT, "data", "things_eeg", f"{sub_tag}-zero-bands", f"{sub_tag}-{BAND_FOLDER[band]}", "test.npy"
        )
        conditions.append((f"zero_{band}", zero_path))
    for seed in args.noise_seeds:
        root = NOISE_ROOTS.get(seed) or os.path.join(REPO_ROOT, "data", f"gaussian-noise_out_seed{seed}")
        for band in BANDS:
            conditions.append((f"noise{seed}_{band}", os.path.join(root, sub_tag, band, "test.npy")))

    if args.only:
        wanted = set(args.only.split(","))
        conditions = [c for c in conditions if c[0] in wanted]

    configs = {v: make_config(v, sat, train_img_features=img_train) for v in args.variants}

    rows = []
    for cond_name, path in conditions:
        if not os.path.exists(path):
            print(f"[Skip] missing {path}")
            continue
        eeg, labels = load_test_eeg(path, args.protocol)
        row = {"condition": cond_name, "path": path}
        for variant in args.variants:
            top1, top5 = run_eval(sat, model, eeg, labels, img_test, configs[variant], device, args.sub_name)
            row[f"{variant}_top1"] = top1
            row[f"{variant}_top5"] = top5
        rows.append(row)
        msg = " | ".join(
            f"{v}: top1={row[f'{v}_top1']:.2f} top5={row[f'{v}_top5']:.2f}" for v in args.variants
            if row[f"{v}_top1"] is not None
        )
        print(f"[Eval] {cond_name:22s} | {msg}", flush=True)

    csv_path = os.path.join(args.out_dir, "sub08_sattc_band_results.csv")
    fieldnames = ["condition", "path"] + [f"{v}_{m}" for v in args.variants for m in ("top1", "top5")]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.4f}" if isinstance(row.get(k), float) else row.get(k, "")) for k in fieldnames})
    print(f"[Done] saved {csv_path}")

    # Summary: grouped by condition type
    def mean_metric(prefix, metric):
        vals = [row[f"{prefix}_{metric}"] for row in rows if row["condition"].startswith(prefix) and row[f"{prefix}_{metric}"] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    print("\n===== Summary (Top-1 / Top-5 %, 200-way) =====")
    for tag, selector in (
        ("original", lambda c: c == "original"),
        ("zero(all bands)", lambda c: c.startswith("zero_")),
        ("noise(all bands, all seeds)", lambda c: c.startswith("noise")),
    ):
        sel = [r for r in rows if selector(r["condition"])]
        if not sel:
            continue
        parts = []
        for v in args.variants:
            t1 = np.mean([r[f"{v}_top1"] for r in sel])
            t5 = np.mean([r[f"{v}_top5"] for r in sel])
            parts.append(f"{v}: {t1:.2f}/{t5:.2f}")
        print(f"  {tag:28s} (n={len(sel):2d}) | " + " | ".join(parts))

    print("\n===== Per-band (zero | mean over noise seeds) =====")
    for band in BANDS:
        z_rows = [r for r in rows if r["condition"] == f"zero_{band}"]
        n_rows = [r for r in rows if r["condition"].startswith("noise") and r["condition"].endswith(f"_{band}")]
        if not z_rows and not n_rows:
            continue
        parts = []
        for v in args.variants:
            if z_rows:
                zt1 = np.mean([r[f"{v}_top1"] for r in z_rows])
                zt5 = np.mean([r[f"{v}_top5"] for r in z_rows])
                parts.append(f"{v}: {zt1:.2f}/{zt5:.2f}")
        print(f"  zero_{band:10s} | " + " | ".join(parts))
        if n_rows:
            parts = []
            for v in args.variants:
                nt1 = np.mean([r[f"{v}_top1"] for r in n_rows])
                nt5 = np.mean([r[f"{v}_top5"] for r in n_rows])
                parts.append(f"{v}: {nt1:.2f}/{nt5:.2f}")
            print(f"  noise_{band:9s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
