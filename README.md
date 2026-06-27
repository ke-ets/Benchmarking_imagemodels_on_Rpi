# RPi Training -- CNN Benchmark Suite

Train and benchmark AlexNet, ResNet101, and VGG16 on a Raspberry Pi (or any machine). Logs per-epoch performance metrics and system resource utilization to CSV, then generates comparative plots.

## Models

| Model | Parameters | Architecture |
|---|---|---|
| AlexNet | ~57M | 5 conv layers + 3 FC layers (4096-wide) |
| ResNet101 | ~42.5M | 101-layer bottleneck residual network |
| VGG16 | ~134M | 13 conv layers + 3 FC layers (4096-wide) |

All models are trained on 224x224 images with 10 output classes.

## Quick Start

```bash
# Clone the repo
git clone https://github.com/<user>/rpi_training.git
cd rpi_training

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate        # Linux/RPi
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt

# Train (auto-downloads CIFAR-10 if no --data-path given)
python train_alexnet.py --epochs 20
python train_resnet.py --epochs 20
python train_vgg.py --epochs 20 --batch-size 8 --accum-steps 2

# Generate comparative plots and summary
python perf_metrics.py
```

## CLI Reference

All three training scripts accept the same arguments:

| Flag | Default | Description |
|---|---|---|
| `--data-path` | None | Path to custom dataset with `images/` + `labels/` folders. Falls back to CIFAR-10 auto-download. |
| `--epochs` | 10 | Number of training epochs |
| `--batch-size` | 16 | Batch size (keep low on RPi) |
| `--accum-steps` | 1 | Gradient accumulation steps. Effective batch = batch-size x accum-steps |
| `--num-workers` | 2 | DataLoader worker processes |
| `--output-dir` | results | Directory for CSV output |
| `--save-checkpoints` | off | Save model `.pt` file after each epoch |

## Custom Dataset Format

If using `--data-path`, the directory should contain:
```
your_dataset/
  images/
    00001.png
    00002.jpg
    ...
  labels/
    00001.txt    # single integer class ID
    00002.txt
    ...
```
Image and label files are matched by filename stem.

## Output

After training, `results/` will contain:

```
results/
  AlexNet_metrics.csv
  ResNet101_metrics.csv
  VGG16_metrics.csv
  loss_curves.png
  accuracy_curves.png
  resource_utilization.png
  epoch_time.png
  training_summary.csv
```

### CSV Columns

`epoch`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `epoch_time_s`, `cpu_percent`, `ram_used_mb`, `ram_percent`, `cpu_temp_c`, `gpu_util_percent`, `gpu_mem_allocated_mb`, `gpu_mem_reserved_mb`

## Raspberry Pi Notes

- Default batch size is 16 (safe for 8 GB RAM). VGG16 may need `--batch-size 8 --accum-steps 2`.
- `num_workers` defaults to 2. The RPi has 4 cores; more workers can cause thrashing.
- CPU temperature is logged automatically on RPi (reads `/sys/class/thermal/thermal_zone0/temp`).
- GPU columns will be zero on the Pi (no CUDA). They activate automatically on GPU machines.
- Training is CPU-only on RPi. Expect ~minutes per epoch for AlexNet, longer for ResNet/VGG.

## Dependencies

- PyTorch + torchvision
- numpy, pandas, matplotlib
- pyyaml, psutil
