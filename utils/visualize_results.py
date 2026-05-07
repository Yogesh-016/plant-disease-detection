"""
Visualize Training Results
Run after training to regenerate all plots.

Usage:
    python utils/visualize_results.py
"""

import json
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from PIL import Image
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from predict import PlantDiseasePredictor, SEVERITY_COLOR

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
MODELS_DIR  = Path("models")
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# 1. Training Curves
# ─────────────────────────────────────────────────────────────
def plot_training_curves():
    history_path = MODELS_DIR / "training_history.json"
    if not history_path.exists():
        print("⚠️  models/training_history.json not found. Train first.")
        return

    with open(history_path) as f:
        h = json.load(f)

    warmup_epochs = 5
    epochs = range(1, len(h["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (tk, vk), title, ylim in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
        [(0, 1.05), (0, None)],
    ):
        ax.plot(epochs, h[tk], label="Train",      color="#2ecc71", linewidth=2.5, marker="o", markersize=3)
        ax.plot(epochs, h[vk], label="Validation", color="#e74c3c", linewidth=2.5, marker="s", markersize=3)
        ax.axvline(warmup_epochs, color="#7f8c8d", linestyle="--", linewidth=1.5, label="Fine-tune starts")
        ax.fill_between(epochs, h[tk], h[vk], alpha=0.08, color="#3498db")
        ax.set_title(f"Model {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        if ylim[1]:
            ax.set_ylim(ylim)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.4)

        # Annotate best val score
        if "accuracy" in tk:
            best_val = max(h[vk])
            best_ep  = h[vk].index(best_val) + 1
            ax.annotate(
                f"Best: {best_val*100:.1f}%",
                xy=(best_ep, best_val),
                xytext=(best_ep + 1, best_val - 0.04),
                arrowprops=dict(arrowstyle="->", color="navy"),
                fontsize=9, color="navy",
            )

    plt.suptitle("PlantVillage — MobileNetV2 Training History", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUTPUTS_DIR / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved → {out}")


# ─────────────────────────────────────────────────────────────
# 2. Prediction Grid (3×3)
# ─────────────────────────────────────────────────────────────
def plot_prediction_grid(data_dir: str = "data/plantvillage-dataset/color", n: int = 9):
    predictor = PlantDiseasePredictor(
        model_path         = str(MODELS_DIR / "plant_disease_model.h5"),
        class_indices_path = str(MODELS_DIR / "class_indices.json"),
    )

    all_imgs = list(Path(data_dir).glob("*/*.jpg"))
    samples  = random.sample(all_imgs, n)

    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 5))

    correct = 0
    for ax, img_path in zip(axes.flatten(), samples):
        result     = predictor.predict(str(img_path), top_k=3)
        true_label = img_path.parent.name
        pred_label = result["top_prediction"]["class"]
        conf       = result["top_prediction"]["confidence"] * 100
        info       = result["disease_info"]
        is_correct = true_label == pred_label
        if is_correct:
            correct += 1

        ax.imshow(Image.open(img_path).convert("RGB"))
        ax.axis("off")

        true_short = true_label.replace("__", " → ").replace("_", " ")
        pred_short = pred_label.replace("__", " → ").replace("_", " ")
        mark  = "✅" if is_correct else "❌"
        color = "#27ae60" if is_correct else "#e74c3c"

        ax.set_title(
            f"{mark} {info['status']}\nPred: {pred_short[:35]}\n({conf:.1f}%)",
            fontsize=8, color=color, fontweight="bold",
        )

    # Hide unused axes
    for ax in axes.flatten()[n:]:
        ax.set_visible(False)

    acc_pct = correct / n * 100
    plt.suptitle(
        f"Sample Predictions — {correct}/{n} Correct ({acc_pct:.0f}%)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    out = OUTPUTS_DIR / "prediction_grid.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved → {out}")


# ─────────────────────────────────────────────────────────────
# 3. Per-Class Confidence Distribution
# ─────────────────────────────────────────────────────────────
def plot_confidence_distribution(data_dir: str = "data/plantvillage-dataset/color", samples_per_class: int = 10):
    predictor = PlantDiseasePredictor(
        model_path         = str(MODELS_DIR / "plant_disease_model.h5"),
        class_indices_path = str(MODELS_DIR / "class_indices.json"),
    )

    data_path    = Path(data_dir)
    class_confs  = {}

    for cls_dir in sorted(data_path.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs   = list(cls_dir.glob("*.jpg"))
        sample = random.sample(imgs, min(samples_per_class, len(imgs)))
        confs  = []
        for img in sample:
            result = predictor.predict(str(img), top_k=1)
            if result["top_prediction"]["class"] == cls_dir.name:
                confs.append(result["top_prediction"]["confidence"] * 100)
        if confs:
            class_confs[cls_dir.name] = np.mean(confs)

    # Sort by confidence
    sorted_items = sorted(class_confs.items(), key=lambda x: x[1])
    labels = [k.replace("__", " → ").replace("_", " ") for k, _ in sorted_items]
    values = [v for _, v in sorted_items]
    colors = ["#e74c3c" if v < 80 else "#e67e22" if v < 90 else "#2ecc71" for v in values]

    fig, ax = plt.subplots(figsize=(10, 14))
    bars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.7)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8)

    ax.axvline(np.mean(values), color="navy", linestyle="--", linewidth=1.5,
               label=f"Mean: {np.mean(values):.1f}%")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Avg. Correct-Class Confidence (%)", fontsize=11)
    ax.set_title("Per-Class Prediction Confidence", fontsize=13, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=10)

    legend_patches = [
        mpatches.Patch(color="#2ecc71", label="≥ 90% confidence"),
        mpatches.Patch(color="#e67e22", label="80–90% confidence"),
        mpatches.Patch(color="#e74c3c", label="< 80% confidence"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")

    plt.tight_layout()
    out = OUTPUTS_DIR / "per_class_confidence.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved → {out}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize plant disease model results")
    parser.add_argument("--data-dir", default="data/plantvillage-dataset/color",
                        help="Path to PlantVillage color folder")
    parser.add_argument("--skip-confidence", action="store_true",
                        help="Skip per-class confidence plot (slow)")
    args = parser.parse_args()

    print("\n📊 Generating all result visualizations...\n")

    print("1️⃣  Training Curves")
    plot_training_curves()

    print("\n2️⃣  Prediction Grid (9 random images)")
    plot_prediction_grid(data_dir=args.data_dir)

    if not args.skip_confidence:
        print("\n3️⃣  Per-Class Confidence Distribution")
        plot_confidence_distribution(data_dir=args.data_dir)

    print(f"\n✅ All plots saved to: outputs/")
