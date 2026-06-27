#!/usr/bin/env python3
"""
Generate comparative plots and a summary table from training CSV logs.

Usage:
    python perf_metrics.py                        # uses results/ directory
    python perf_metrics.py --results-dir my_run/  # custom directory
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_all_csvs(results_dir: str) -> dict[str, pd.DataFrame]:
    """Load all *_metrics.csv files, keyed by model name."""
    pattern = os.path.join(results_dir, "*_metrics.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No *_metrics.csv files found in {results_dir}")
        sys.exit(1)

    data = {}
    for f in files:
        name = Path(f).stem.replace("_metrics", "")
        df = pd.read_csv(f)
        if not df.empty:
            data[name] = df
            print(f"  Loaded {name}: {len(df)} epochs")

    return data


def plot_loss_curves(data: dict[str, pd.DataFrame], output_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Loss Curves", fontsize=14, fontweight="bold")

    for name, df in data.items():
        ax1.plot(df["epoch"], df["train_loss"], label=name, marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    for name, df in data.items():
        ax2.plot(df["epoch"], df["val_loss"], label=name, marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Validation Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "loss_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_accuracy_curves(data: dict[str, pd.DataFrame], output_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Accuracy Curves", fontsize=14, fontweight="bold")

    for name, df in data.items():
        ax1.plot(df["epoch"], df["train_acc"], label=name, marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Training Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    for name, df in data.items():
        ax2.plot(df["epoch"], df["val_acc"], label=name, marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "accuracy_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_resource_utilization(data: dict[str, pd.DataFrame], output_dir: str):
    has_temp = any(
        "cpu_temp_c" in df.columns and df["cpu_temp_c"].sum() > 0
        for df in data.values()
    )
    has_gpu = any(
        "gpu_util_percent" in df.columns and df["gpu_util_percent"].sum() > 0
        for df in data.values()
    )

    n_plots = 2 + int(has_temp) + int(has_gpu)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    fig.suptitle("Resource Utilization", fontsize=14, fontweight="bold")

    idx = 0

    for name, df in data.items():
        axes[idx].plot(df["epoch"], df["cpu_percent"], label=name, marker="o", markersize=3)
    axes[idx].set_xlabel("Epoch")
    axes[idx].set_ylabel("CPU %")
    axes[idx].set_title("CPU Utilization")
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)
    idx += 1

    for name, df in data.items():
        axes[idx].plot(df["epoch"], df["ram_used_mb"], label=name, marker="o", markersize=3)
    axes[idx].set_xlabel("Epoch")
    axes[idx].set_ylabel("RAM (MB)")
    axes[idx].set_title("Process RAM Usage")
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)
    idx += 1

    if has_temp:
        for name, df in data.items():
            if "cpu_temp_c" in df.columns:
                axes[idx].plot(df["epoch"], df["cpu_temp_c"], label=name, marker="o", markersize=3)
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("Temp (C)")
        axes[idx].set_title("CPU Temperature")
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
        idx += 1

    if has_gpu:
        for name, df in data.items():
            if "gpu_util_percent" in df.columns:
                axes[idx].plot(df["epoch"], df["gpu_util_percent"], label=name, marker="o", markersize=3)
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("GPU %")
        axes[idx].set_title("GPU Utilization")
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "resource_utilization.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_epoch_time(data: dict[str, pd.DataFrame], output_dir: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, df in data.items():
        ax.plot(df["epoch"], df["epoch_time_s"], label=name, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Time (s)")
    ax.set_title("Epoch Training Time", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "epoch_time.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def generate_summary(data: dict[str, pd.DataFrame], output_dir: str):
    rows = []
    for name, df in data.items():
        last = df.iloc[-1]
        rows.append({
            "model": name,
            "epochs": int(last["epoch"]),
            "final_train_loss": round(last["train_loss"], 4),
            "final_train_acc": round(last["train_acc"], 2),
            "final_val_loss": round(last["val_loss"], 4),
            "final_val_acc": round(last["val_acc"], 2),
            "best_val_acc": round(df["val_acc"].max(), 2),
            "best_val_epoch": int(df.loc[df["val_acc"].idxmax(), "epoch"]),
            "total_time_s": round(df["epoch_time_s"].sum(), 1),
            "avg_epoch_time_s": round(df["epoch_time_s"].mean(), 1),
            "peak_ram_mb": round(df["ram_used_mb"].max(), 1),
            "avg_cpu_percent": round(df["cpu_percent"].mean(), 1),
        })

    summary = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "training_summary.csv")
    summary.to_csv(csv_path, index=False)
    print(f"  Saved {csv_path}")
    print()
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Generate training performance reports")
    parser.add_argument("--results-dir", type=str, default="results",
                       help="Directory containing *_metrics.csv files")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    results_dir = str(repo_root / args.results_dir)

    print(f"Loading metrics from {results_dir}")
    data = load_all_csvs(results_dir)

    print("\nGenerating plots...")
    plot_loss_curves(data, results_dir)
    plot_accuracy_curves(data, results_dir)
    plot_resource_utilization(data, results_dir)
    plot_epoch_time(data, results_dir)

    print("\nGenerating summary...")
    generate_summary(data, results_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
