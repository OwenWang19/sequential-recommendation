"""
Generate publication-quality plots for the sequential recommendation project.
Reads results from ablation experiments and produces:
1. Model comparison bar chart
2. Training loss curves
3. Sequence length ablation
4. Attention heads ablation
5. Metric radar chart
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0"]
SAVE_DIR = "plots"


def load_results(results_dir):
    """Load ablation results."""
    path = os.path.join(results_dir, "ablation_results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_history(results_dir, name, model):
    """Load training history for a specific experiment."""
    path = os.path.join(results_dir, name, f"{model}_history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def plot_model_comparison(results, save_dir):
    """Bar chart comparing all models on key metrics."""
    models = ["bprmf", "gru4rec", "sasrec", "sasrec_plus"]
    labels = ["BPR-MF", "GRU4Rec", "SASRec", "SASRec+"]
    metrics = ["HR@10", "NDCG@10", "Recall@20"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    for i, metric in enumerate(metrics):
        values = []
        for model in models:
            key = f"model_{model}"
            val = results.get(key, {}).get(metric, 0)
            values.append(val)

        bars = axes[i].bar(labels, values, color=COLORS[:len(models)], edgecolor="white", width=0.6)
        axes[i].set_title(metric, fontweight="bold")
        axes[i].set_ylim(0, max(values) * 1.25 if values else 1)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

        # Value labels
        for bar, val in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                         f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle("Model Comparison on Amazon Beauty", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "model_comparison.png"))
    plt.close()
    print("  Saved model_comparison.png")


def plot_training_curves(results_dir, save_dir):
    """Training loss curves for all models."""
    models = [("bprmf", "BPR-MF"), ("gru4rec", "GRU4Rec"),
              ("sasrec", "SASRec"), ("sasrec_plus", "SASRec+")]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    for i, (model, label) in enumerate(models):
        history = load_history(results_dir, f"model_{model}", model)
        losses = history.get("train_loss", [])
        if losses:
            axes[0].plot(range(1, len(losses) + 1), losses, label=label,
                         color=COLORS[i], linewidth=2)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss (BPR)")
    axes[0].set_title("Training Loss Curves", fontweight="bold")
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Validation NDCG@10 curves
    for i, (model, label) in enumerate(models):
        history = load_history(results_dir, f"model_{model}", model)
        val_metrics = history.get("val_metrics", [])
        ndcg_vals = [m.get("NDCG@10", 0) for m in val_metrics]
        if ndcg_vals:
            axes[1].plot(range(1, len(ndcg_vals) + 1), ndcg_vals, label=label,
                         color=COLORS[i], linewidth=2)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NDCG@10")
    axes[1].set_title("Validation NDCG@10", fontweight="bold")
    axes[1].legend()
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.close()
    print("  Saved training_curves.png")


def plot_seqlen_ablation(results, save_dir):
    """Line chart: sequence length vs metrics."""
    seq_lens = [10, 20, 30, 50]
    metrics = ["HR@10", "NDCG@10", "Recall@20"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, metric in enumerate(metrics):
        values = [results.get(f"seqlen_{sl}", {}).get(metric, 0) for sl in seq_lens]
        ax.plot(seq_lens, values, marker="o", label=metric, color=COLORS[i],
                linewidth=2, markersize=8)

    ax.set_xlabel("Maximum Sequence Length")
    ax.set_ylabel("Metric Value")
    ax.set_title("Effect of Sequence Length (SASRec+)", fontweight="bold")
    ax.set_xticks(seq_lens)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "seqlen_ablation.png"))
    plt.close()
    print("  Saved seqlen_ablation.png")


def plot_heads_ablation(results, save_dir):
    """Bar chart: number of attention heads vs metrics."""
    heads = [1, 2, 4]
    metrics = ["HR@10", "NDCG@10", "Recall@20"]

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(heads))
    width = 0.25

    for i, metric in enumerate(metrics):
        values = [results.get(f"heads_{h}", {}).get(metric, 0) for h in heads]
        ax.bar(x + i * width, values, width, label=metric, color=COLORS[i], edgecolor="white")

    ax.set_xlabel("Number of Attention Heads")
    ax.set_ylabel("Metric Value")
    ax.set_title("Effect of Attention Heads (SASRec+)", fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([str(h) for h in heads])
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "heads_ablation.png"))
    plt.close()
    print("  Saved heads_ablation.png")


def plot_results_table(results, save_dir):
    """Generate a results summary table as an image."""
    models = ["bprmf", "gru4rec", "sasrec", "sasrec_plus"]
    labels = ["BPR-MF", "GRU4Rec", "SASRec", "SASRec+"]
    metrics = ["HR@5", "HR@10", "NDCG@5", "NDCG@10", "Recall@10", "Recall@20"]

    cell_text = []
    for model in models:
        key = f"model_{model}"
        row = [f"{results.get(key, {}).get(m, 0):.4f}" for m in metrics]
        cell_text.append(row)

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=labels,
        colLabels=metrics,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Style header
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2196F3")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == -1:
            cell.set_facecolor("#E3F2FD")
            cell.set_text_props(fontweight="bold")

    ax.set_title("Test Results Summary", fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "results_table.png"))
    plt.close()
    print("  Saved results_table.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--save_dir", type=str, default="plots")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print("Loading results...")
    results = load_results(args.results_dir)

    if not results:
        print("No results found. Run ablation experiments first:")
        print("  python src/run_ablation.py")
        return

    print("Generating plots...")
    plot_model_comparison(results, args.save_dir)
    plot_training_curves(args.results_dir, args.save_dir)
    plot_seqlen_ablation(results, args.save_dir)
    plot_heads_ablation(results, args.save_dir)
    plot_results_table(results, args.save_dir)

    print(f"\nAll plots saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
