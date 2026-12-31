"""
Visualize band-ablation Expected Result 1:

  Acc_zero ≈ Acc_noise ≈ Acc_ori  (almost no drop)

Meaning: destroying this band (zero or power-matched noise) barely hurts retrieval,
so the band may carry little task-relevant info (or the model has redundancy/shortcuts).

Produces:
  1) accuracy bar chart (Top-1 / Top-5)
  2) side-by-side retrieval grids for the same query images under ori / zero / noise

Example:
  python analysis/visualize_band_ablation_result1.py \\
    --band alpha \\
    --eeg_ori_dir data/things_eeg/preprocessed_eeg \\
    --eeg_zero_dir data/things_eeg/preprocessed_eeg_zero_alpha_fourier \\
    --eeg_noise_dir data/things_eeg/preprocessed_eeg_gauss_alpha \\
    --checkpoint_path path/to/checkpoint_last.pth \\
    --sub_id 8 \\
    --out_dir analysis/band_ablation_alpha_sub08
"""

from __future__ import annotations

import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader

from module.dataset import EEGPreImageDataset
from module.eeg_encoder.model import EEGProject
from module.projector import ProjectorLinear
from module.util import retrieve_all


CONDITIONS = ("ori", "zero", "noise")
CONDITION_LABELS = {
    "ori": "Original",
    "zero": "Band Zero",
    "noise": "Power-matched Noise",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_features(args, eeg_data_dir: str, device: torch.device):
    dataset = EEGPreImageDataset(
        args.sub_id,
        eeg_data_dir,
        args.selected_channels,
        args.time_window,
        args.image_feature_dir,
        args.text_feature_dir,
        True,
        args.image_aug_feature_dir,
        True,
        False,
        None,
        False,
        True,
        False,
    )
    dataloader = DataLoader(dataset, batch_size=200, shuffle=False)

    latent_dim = dataset.image_features.shape[-1]
    n_ch = len(args.selected_channels) if args.selected_channels else dataset.channels_num
    model = EEGProject(
        feature_dim=latent_dim,
        eeg_sample_points=args.time_window[1] - args.time_window[0],
        channels_num=n_ch,
    ).to(device)
    eeg_projector = ProjectorLinear(latent_dim, args.feature_dim).to(device)
    img_projector = ProjectorLinear(latent_dim, args.feature_dim).to(device)

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    eeg_projector.load_state_dict(checkpoint["eeg_projector_state_dict"])
    img_projector.load_state_dict(checkpoint["img_projector_state_dict"])

    model.eval()
    eeg_projector.eval()
    img_projector.eval()

    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            image_feature_batch = batch[1].to(device)
            eeg_feature_batch = eeg_projector(model(eeg_batch))
            image_feature_batch = img_projector(image_feature_batch)

    return (
        eeg_feature_batch.cpu().numpy(),
        image_feature_batch.cpu().numpy(),
    )


def compute_acc(eeg_features: np.ndarray, image_features: np.ndarray) -> dict[str, float]:
    top5_count, top1_count, total = retrieve_all(eeg_features, image_features, average=True)
    return {
        "top1": top1_count / total * 100.0,
        "top5": top5_count / total * 100.0,
        "n": float(total),
    }


def classify_pattern(acc: dict[str, dict[str, float]], tol: float) -> str:
    """Heuristic label for Expected Result 1 vs other patterns."""
    a_ori = acc["ori"]["top1"]
    a_zero = acc["zero"]["top1"]
    a_noise = acc["noise"]["top1"]

    drop_zero = a_ori - a_zero
    drop_noise = a_ori - a_noise

    if abs(a_zero - a_noise) <= tol and drop_zero <= tol and drop_noise <= tol:
        return (
            "Expected Result 1: Acc_zero ≈ Acc_noise ≈ Acc_ori\n"
            "Band likely carries little task-relevant info "
            "(or model has redundancy / shortcuts)."
        )
    if drop_zero > tol and abs(a_noise - a_ori) <= tol:
        return (
            "Power confound pattern: Acc_zero drops, Acc_noise ≈ Acc_ori\n"
            "Drop from zeroing may be mostly power loss, not information."
        )
    if drop_zero > tol and drop_noise > tol:
        return (
            "Information-bearing pattern: both zero and noise hurt\n"
            "Band likely carries task-relevant structure beyond power."
        )
    return (
        f"Mixed pattern: ori={a_ori:.1f}, zero={a_zero:.1f}, noise={a_noise:.1f}\n"
        "Inspect numbers; may need more subjects / bands."
    )


def plot_accuracy_bars(
    acc: dict[str, dict[str, float]],
    band: str,
    out_path: str,
    interpretation: str,
) -> None:
    labels = [CONDITION_LABELS[c] for c in CONDITIONS]
    top1 = [acc[c]["top1"] for c in CONDITIONS]
    top5 = [acc[c]["top5"] for c in CONDITIONS]

    x = np.arange(len(CONDITIONS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1 Acc (%)", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, top5, width, label="Top-5 Acc (%)", color="#55A868")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Band ablation ({band}): Original vs Zero vs Noise")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, max(max(top1), max(top5)) * 1.25 + 1)

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.text(0.5, -0.02, interpretation, ha="center", va="top", fontsize=10, wrap=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved accuracy chart: {out_path}")


def build_image_list(image_dir: str) -> list[str]:
    image_classes = sorted(os.listdir(image_dir))
    image_list = []
    for cls in image_classes:
        cls_path = os.path.join(image_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in sorted(os.listdir(cls_path)):
            image_list.append(os.path.join(cls_path, f))
    return image_list


def draw_retrieval_comparison(
    image_list: list[str],
    query_indices: list[int],
    topk_by_cond: dict[str, np.ndarray],
    out_path: str,
    k: int,
    band: str,
) -> None:
    """
    Rows = query samples; column groups = ori / zero / noise.
    Within each group: Seen + Top-1 .. Top-k (Seen shown once at left).
    """
    n_queries = len(query_indices)
    # layout: Seen | gap | ori tops | gap | zero tops | gap | noise tops
    group_cols = k
    # total content cols = 1 (seen) + 3 * k, plus 3 gaps
    width_ratios = [1.0, 0.15]
    for gi, _ in enumerate(CONDITIONS):
        width_ratios.extend([1.0] * group_cols)
        if gi < len(CONDITIONS) - 1:
            width_ratios.append(0.15)

    n_grid_cols = len(width_ratios)
    fig = plt.figure(figsize=(2.0 * (1 + 3 * k), 2.2 * n_queries + 0.8))
    gs = GridSpec(n_queries + 1, n_grid_cols, width_ratios=width_ratios, wspace=0.05, hspace=0.15)

    # header labels
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("Seen", fontsize=12, fontweight="bold")
    ax0.axis("off")

    col = 2
    for cond in CONDITIONS:
        ax = fig.add_subplot(gs[0, col])
        ax.set_title(CONDITION_LABELS[cond], fontsize=12, fontweight="bold")
        ax.axis("off")
        col += group_cols + 1

    for r, qidx in enumerate(query_indices):
        row = r + 1
        query_img = image_list[qidx]

        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(Image.open(query_img).resize((224, 224)), interpolation="none")
        ax.axis("off")

        col = 2
        for cond in CONDITIONS:
            tops = topk_by_cond[cond][qidx]
            for j in range(k):
                ax = fig.add_subplot(gs[row, col + j])
                hit_path = image_list[int(tops[j])]
                ax.imshow(Image.open(hit_path).resize((224, 224)), interpolation="none")
                if hit_path == query_img:
                    rect = Rectangle(
                        (0, 0), 224, 224, linewidth=4, edgecolor="#B40046", facecolor="none"
                    )
                    ax.add_patch(rect)
                ax.axis("off")
                if r == 0:
                    ax.set_xlabel(f"Top{j + 1}", fontsize=8)
            col += group_cols + 1

    fig.suptitle(f"Retrieval comparison under {band} ablation", fontsize=14, y=0.98)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved retrieval grid: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize Expected Result 1 for band ablation (ori / zero / noise)"
    )
    parser.add_argument("--band", type=str, default="alpha", help="band name for titles")
    parser.add_argument("--eeg_ori_dir", type=str, required=True)
    parser.add_argument("--eeg_zero_dir", type=str, required=True)
    parser.add_argument("--eeg_noise_dir", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--image_feature_dir", type=str, default="data/things_eeg/image_feature/RN50")
    parser.add_argument(
        "--image_aug_feature_dir",
        nargs="+",
        default=["data/things_eeg/image_feature/RN50/GaussianBlur-GaussianNoise-LowResolution-Mosaic"],
    )
    parser.add_argument("--text_feature_dir", type=str, default="")
    parser.add_argument("--image_dir", type=str, default="data/things_eeg/image_set/test_images")
    parser.add_argument("--feature_dim", type=int, default=512)
    parser.add_argument("--sub_id", nargs="+", type=int, default=[8])
    parser.add_argument(
        "--selected_channels",
        nargs="+",
        default=[
            "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
            "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
        ],
    )
    parser.add_argument("--time_window", nargs=2, type=int, default=[0, 250])
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument(
        "--tol",
        type=float,
        default=2.0,
        help="accuracy tolerance (%% points) for Acc_zero ≈ Acc_noise ≈ Acc_ori",
    )
    parser.add_argument("--out_dir", type=str, default="analysis/band_ablation_vis")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dirs = {
        "ori": args.eeg_ori_dir,
        "zero": args.eeg_zero_dir,
        "noise": args.eeg_noise_dir,
    }

    features = {}
    acc = {}
    for cond, path in dirs.items():
        print(f"\n>>> Evaluating [{cond}] from {path}")
        eeg_f, img_f = load_features(args, path, device)
        features[cond] = (eeg_f, img_f)
        acc[cond] = compute_acc(eeg_f, img_f)
        print(f"  Top-1: {acc[cond]['top1']:.2f}%  Top-5: {acc[cond]['top5']:.2f}%")

    interpretation = classify_pattern(acc, args.tol)
    print("\n" + interpretation)

    # save numeric summary
    summary_path = os.path.join(args.out_dir, f"acc_summary_{args.band}.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"band={args.band}\nsub_id={args.sub_id}\n")
        for cond in CONDITIONS:
            f.write(
                f"{cond}: top1={acc[cond]['top1']:.2f} top5={acc[cond]['top5']:.2f}\n"
            )
        f.write("\n" + interpretation + "\n")
    print(f"Saved summary: {summary_path}")

    plot_accuracy_bars(
        acc,
        args.band,
        os.path.join(args.out_dir, f"acc_bars_{args.band}.png"),
        interpretation,
    )

    # retrieval grids on shared queries
    image_list = build_image_list(args.image_dir)
    n_img = features["ori"][1].shape[0]
    query_indices = random.sample(range(n_img), min(args.num_samples, n_img))

    topk_by_cond = {}
    for cond in CONDITIONS:
        eeg_f, img_f = features[cond]
        sim = cosine_similarity(eeg_f, img_f)
        topk_by_cond[cond] = np.argsort(sim, axis=1)[:, -args.topk :][:, ::-1]

    draw_retrieval_comparison(
        image_list,
        query_indices,
        topk_by_cond,
        os.path.join(args.out_dir, f"retrieval_{args.band}.png"),
        args.topk,
        args.band,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
