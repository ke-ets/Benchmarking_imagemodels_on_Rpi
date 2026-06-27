#!/usr/bin/env python3
"""Train ResNet101 with per-epoch metrics and resource monitoring."""

import argparse
import csv
import os
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.resnet101 import ResNet
from utils.resource_monitor import ResourceMonitor
from utils.data_utils import get_data_loaders
from utils.trainer import build_optimizer, train_one_epoch, validate

MODEL_NAME = "ResNet101"
CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "resnet101.yaml"


def parse_args():
    p = argparse.ArgumentParser(description=f"Train {MODEL_NAME}")
    p.add_argument("--data-path", type=str, default=None,
                   help="Path to custom dataset (images/ + labels/). Falls back to CIFAR-10.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum-steps", type=int, default=1,
                   help="Gradient accumulation steps (effective batch = batch-size * accum-steps)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--save-checkpoints", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    n_cores = os.cpu_count() or 4
    torch.set_num_threads(n_cores)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{MODEL_NAME}] device={device}  threads={n_cores}")

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    model = ResNet(device=str(device), args=config["model_args"])
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{MODEL_NAME}] parameters={n_params:,} ({n_params/1e6:.1f}M)")

    train_loader, val_loader = get_data_loaders(
        config, data_path=args.data_path,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    optimizer = build_optimizer(model, config)

    repo_root = Path(__file__).resolve().parent
    output_dir = repo_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{MODEL_NAME}_metrics.csv"

    ckpt_dir = repo_root / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_s",
        "cpu_percent", "ram_used_mb", "ram_percent", "cpu_temp_c",
        "gpu_util_percent", "gpu_mem_allocated_mb", "gpu_mem_reserved_mb",
    ]

    monitor = ResourceMonitor(interval_s=1.0)
    monitor.start()

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            monitor.reset()

            train_metrics = train_one_epoch(
                model, train_loader, optimizer, accum_steps=args.accum_steps
            )
            val_metrics = validate(model, val_loader)
            resource = monitor.snapshot()

            row = {"epoch": epoch, **train_metrics, **val_metrics, **resource}
            writer.writerow(row)
            f.flush()

            print(
                f"  epoch {epoch}/{args.epochs}  "
                f"train_loss={train_metrics['train_loss']:.4f}  "
                f"train_acc={train_metrics['train_acc']:.2f}%  "
                f"val_loss={val_metrics['val_loss']:.4f}  "
                f"val_acc={val_metrics['val_acc']:.2f}%  "
                f"time={train_metrics['epoch_time_s']:.1f}s  "
                f"RAM={resource['ram_used_mb']:.0f}MB"
            )

            if args.save_checkpoints:
                torch.save(model.state_dict(), ckpt_dir / f"{MODEL_NAME}_epoch{epoch}.pt")

    monitor.stop()
    print(f"[{MODEL_NAME}] Done. Metrics saved to {csv_path}")


if __name__ == "__main__":
    main()
