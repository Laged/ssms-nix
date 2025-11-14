# SSMs Event Cameras - Nix Development Environment

A reproducible Nix-based development environment for testing and running the [State Space Models for Event Cameras](https://github.com/uzh-rpg/ssms_event_cameras) project.

## Project Goal

This repository provides a **reproducible, Nix-based development environment** to run and test the S5-ViT (State Space Model Vision Transformer) model for event-based object detection. The end goal is to have the ssms_event_cameras framework fully operational through a `flake.nix` configuration, eliminating dependency issues and ensuring reproducibility across different systems.

### Hackathon Context

This project is part of the **Sensofusion hackathon challenge** to detect high-speed drones using event cameras. See the [📚 Documentation](#-documentation) section below for the complete hackathon plan and strategy.

## 📚 Documentation

**Complete documentation is available in the [`docs/`](docs/) directory.**

### Quick Links

| Document | Description |
|----------|-------------|
| **[📖 Documentation Index](docs/index.md)** | **Start here** - Complete guide to all documentation |
| [🎯 Hackathon Plan](docs/00_hackathon_plan.md) | Main strategy for the Sensofusion challenge |
| [🔧 Setup Notes](docs/06_setup_notes.md) | First-time installation and verification |
| [💻 Platform Support](docs/07_platform_support.md) | Linux vs. macOS compatibility guide |
| [🔨 Fix Instructions](docs/08_fix_instructions.md) | Troubleshooting build errors |

**For the full documentation structure, see [docs/index.md](docs/index.md)**

## What is SSMs Event Cameras?

**State Space Models for Event Cameras** (S5-ViT) is a CVPR 2024 Spotlight paper that introduces an advanced object detection framework specifically designed for event cameras. Event cameras are neuromorphic sensors that capture visual information asynchronously with extremely high temporal resolution, making them ideal for detecting fast-moving objects where traditional cameras suffer from motion blur.

### Key Features

- **S5-ViT Architecture**: Replaces the recurrent (RNN) backbone from RVT with a State Space Model (S5) for more efficient sequence modeling
- **Parallel Scanning**: Eliminates the need for sequential 'for' loops over the sequence dimension using a parallel scanning algorithm
- **High Performance**: Achieves 47.7 mAP on Gen1 and 47.8 mAP on 1 Mpx datasets (base model)
- **Multi-GPU Training**: Supports single-node multi-GPU training for faster model development

### Architecture Overview

The S5-ViT model uses:
- **S5 (Simplified State Space)** layers instead of RNNs for temporal sequence modeling
- **4-stage hierarchical Vision Transformer (ViT)** backbone
- **YOLOX-style detection head** for object detection
- **Event tensor representations** from preprocessed HDF5 data

## Repository Structure

```
ssms-nix/
├── README.md                    # This file - Quick start guide
├── flake.nix                    # Nix environment with platform detection
├── flake.lock                   # Locked dependencies
├── .gitignore                   # Git ignore rules
│
├── ssms_event_cameras/          # Cloned S5-ViT repository
│   ├── README.md
│   ├── RVT/                     # Core framework
│   │   ├── train.py            # Training script
│   │   ├── validation.py       # Evaluation script
│   │   ├── models/             # Model implementations
│   │   │   └── layers/s5/      # S5 State Space Model layers
│   │   ├── config/             # Hydra configuration files
│   │   ├── data/               # Data loaders
│   │   └── scripts/            # Preprocessing scripts
│   └── scripts/                # Example training/evaluation commands
│       ├── 1mpx/               # 1 Mpx (Gen4) dataset scripts
│       └── gen1/               # Gen1 dataset scripts
│
└── docs/                        # 📚 Complete documentation
    ├── index.md                 # Documentation index (start here!)
    ├── 00_hackathon_plan.md     # Main hackathon strategy
    ├── 01_event_based_drones_summary.md
    ├── 02_ssms_for_drones.md    # S5-ViT adaptation plan
    ├── 03_dataset_for_drones.md # Dataset preparation guide
    ├── 04_ssms_event_cameras_reference.md
    ├── 05_state_space_models_paper.pdf
    ├── 06_setup_notes.md        # Setup & troubleshooting
    ├── 07_platform_support.md   # Platform compatibility
    └── 08_fix_instructions.md   # Build error fixes
```

## Quick Start

### Prerequisites

- Nix with flakes enabled
- **For training/evaluation:** NVIDIA GPU with CUDA support (GTX 1080 or better)
- **For development only:** Any platform (Linux, macOS Intel/Apple Silicon)
- Pre-trained checkpoints and datasets (see below)

**Platform Support:** This flake works on multiple platforms with different capabilities:
- ✅ **Linux + NVIDIA GPU** - Full support (training & evaluation)
- ⚠️ **macOS (M1/M2/M3/M4)** - Development only (MPS limited, very slow)
- ⚠️ **Linux/macOS CPU-only** - Testing only (extremely slow)

📖 **See [PLATFORM_SUPPORT.md](PLATFORM_SUPPORT.md) for detailed platform comparison and recommendations.**

### Installation

**Is `nix develop` enough to install?**

Yes! Running `nix develop` will create an isolated development environment with all dependencies installed and available. Nothing is installed globally - all packages are managed by Nix and available only within the development shell.

**First-time setup:**
- ⏱️ **Time:** 20-60 minutes (one-time download of PyTorch + CUDA)
- 💾 **Download:** ~5-8 GB
- 💿 **Disk space:** ~15-20 GB
- ⚡ **Subsequent runs:** < 5 seconds (everything is cached)

The first run downloads:
- Python 3.11 and all packages
- PyTorch 2.2.1 with CUDA 11.8 support (~2-3 GB)
- CUDA Toolkit libraries (several GB)
- Additional ML/data processing packages

**See [docs/06_setup_notes.md](docs/06_setup_notes.md) for detailed setup information and troubleshooting.**

You can also use `nix run` commands without entering a shell (see below).

### Usage Options

**Option 1: Using `nix run` (Recommended for Quick Tasks)**

Run evaluation or training directly without entering a development shell:

```bash
# Show help and available commands
nix run .#info

# Run evaluation
DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt nix run .#evaluate

# Run training
DATA_DIR=/path/to/gen4 nix run .#train
```

**Option 2: Using `nix develop` (Recommended for Development)**

Enter a development shell for interactive work:

```bash
# Enter the development shell
nix develop

# Available commands inside the shell:
s5-info       # Show setup instructions
s5-evaluate   # Run evaluation
s5-train      # Run training

# Or run Python commands directly
python ssms_event_cameras/RVT/validation.py [args...]
```

### 1. Download Required Data

#### Datasets
Choose one or both preprocessed datasets:

| Dataset | Size | Download | CRC32 |
|---------|------|----------|-------|
| **Gen1** | ~50GB | [gen1.tar](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar) | `5acab6f3` |
| **1 Mpx (Gen4)** | ~200GB | [gen4.tar](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar) | `c5ec7c38` |

#### Pre-trained Checkpoints

| Dataset | Model Size | mAP | Download |
|---------|------------|-----|----------|
| Gen1 | Base | 47.7 | [gen1_base.ckpt](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen1_base.ckpt) |
| Gen1 | Small | 46.6 | [gen1_small.ckpt](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen1_small.ckpt) |
| 1 Mpx | Base | 47.8 | [gen4_base.ckpt](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen4_base.ckpt) |
| 1 Mpx | Small | 46.5 | [gen4_small.ckpt](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen4_small.ckpt) |

### 2. Run Evaluation

#### Using `nix run` (Simple)

```bash
# Gen4 (1 Mpx) Small Model - Default settings
DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt nix run .#evaluate

# Gen1 Small Model
DATA_DIR=/path/to/gen1 CKPT_PATH=/path/to/gen1_small.ckpt DATASET=gen1 nix run .#evaluate

# Gen4 Base Model
DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_base.ckpt MODEL_SIZE=base nix run .#evaluate

# Custom GPU and batch size
DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt GPU_ID=1 BATCH_SIZE=8 nix run .#evaluate
```

#### Environment Variables for Evaluation

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `DATA_DIR` | Yes | - | Path to dataset directory |
| `CKPT_PATH` | Yes | - | Path to checkpoint file |
| `DATASET` | No | `gen4` | Dataset type: `gen4` or `gen1` |
| `MODEL_SIZE` | No | `small` | Model size: `base` or `small` |
| `GPU_ID` | No | `0` | GPU device ID |
| `BATCH_SIZE` | No | Auto | Batch size (12 for gen4, 8 for gen1) |

#### Using Python Directly (Advanced)

If you're inside `nix develop` and want full control:

```bash
# Gen1 Dataset (Small Model)
python ssms_event_cameras/RVT/validation.py \
  dataset=gen1 \
  dataset.path=/path/to/gen1 \
  checkpoint=/path/to/gen1_small.ckpt \
  use_test_set=1 \
  hardware.gpus=0 \
  +experiment/gen1="small.yaml" \
  batch_size.eval=8 \
  model.postprocess.confidence_threshold=0.001

# 1 Mpx Dataset (Base Model)
python ssms_event_cameras/RVT/validation.py \
  dataset=gen4 \
  dataset.path=/path/to/gen4 \
  checkpoint=/path/to/gen4_base.ckpt \
  use_test_set=1 \
  hardware.gpus=0 \
  +experiment/gen4="base.yaml" \
  batch_size.eval=12 \
  model.postprocess.confidence_threshold=0.001
```

## Dependencies

The Nix flake provides all required dependencies:

### Core Framework
- **Python**: 3.11
- **PyTorch**: 2.2.1 with CUDA 11.8 support
- **torchvision**: 0.17.1
- **torchaudio**: 2.2.1

### Deep Learning & Training
- **lightning**: PyTorch Lightning framework
- **wandb**: Weights & Biases for experiment tracking
- **hydra-core**: Configuration management

### Data Processing
- **h5py**: HDF5 file handling
- **hdf5plugin**: HDF5 compression plugins
- **numba**: JIT compilation for performance
- **pandas**: Data manipulation
- **numpy**: Numerical computing

### Computer Vision
- **opencv-python**: Image processing
- **pycocotools**: COCO dataset utilities
- **bbox-visualizer**: Bounding box visualization

### Utilities
- **einops**: Tensor operations
- **tqdm**: Progress bars
- **tabulate**: Table formatting
- **plotly**: Interactive visualizations
- **tensorboardX**: TensorBoard logging
- **lovely-tensors**: Tensor pretty-printing

### Scientific Computing
- **pykeops**: Symbolic matrix operations
- **scikit-learn**: Machine learning utilities
- **StrEnum**: String enumeration support

## Training

### Using `nix run` (Simple)

```bash
# Gen4 (1 Mpx) - Default: Small model, 2 GPUs, batch size 6 per GPU
DATA_DIR=/path/to/gen4 nix run .#train

# Gen4 Base Model
DATA_DIR=/path/to/gen4 MODEL_SIZE=base nix run .#train

# Gen1 - Default: Small model, 1 GPU, batch size 8
DATA_DIR=/path/to/gen1 DATASET=gen1 nix run .#train

# Custom GPU configuration
DATA_DIR=/path/to/gen4 GPU_IDS="[0,1,2,3]" BATCH_SIZE_PER_GPU=3 nix run .#train

# Custom W&B settings
DATA_DIR=/path/to/gen4 WANDB_PROJECT=my_project WANDB_GROUP=experiment1 nix run .#train
```

### Environment Variables for Training

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `DATA_DIR` | Yes | - | Path to dataset directory |
| `DATASET` | No | `gen4` | Dataset type: `gen4` or `gen1` |
| `MODEL_SIZE` | No | `small` | Model size: `base` or `small` |
| `GPU_IDS` | No | Auto | GPU IDs (`[0,1]` for gen4, `0` for gen1) |
| `BATCH_SIZE_PER_GPU` | No | Auto | Batch size per GPU (6 for gen4, 8 for gen1) |
| `WANDB_PROJECT` | No | `ssms_event_cameras` | W&B project name |
| `WANDB_GROUP` | No | Auto | W&B group (`1mpx` for gen4, `gen1` for gen1) |

### Using Python Directly (Advanced)

If you're inside `nix develop` and want full control:

#### 1 Mpx Dataset (Requires 2x A100 80GB GPUs)

```bash
python ssms_event_cameras/RVT/train.py \
  model=rnndet \
  dataset=gen4 \
  dataset.path=/path/to/gen4 \
  wandb.project_name=ssms_event_cameras \
  wandb.group_name=1mpx \
  +experiment/gen4="base.yaml" \
  hardware.gpus=[0,1] \
  batch_size.train=6 \
  batch_size.eval=6 \
  hardware.num_workers.train=12 \
  hardware.num_workers.eval=4
```

#### Gen1 Dataset (Requires 1x A100 80GB GPU)

```bash
python ssms_event_cameras/RVT/train.py \
  model=rnndet \
  dataset=gen1 \
  dataset.path=/path/to/gen1 \
  wandb.project_name=ssms_event_cameras \
  wandb.group_name=gen1 \
  +experiment/gen1="base.yaml" \
  hardware.gpus=0 \
  batch_size.train=8 \
  batch_size.eval=8 \
  hardware.num_workers.train=24 \
  hardware.num_workers.eval=8
```

### Learning Rate Scaling
If changing the effective batch size, scale the learning rate:

```
lr = 2e-4 * sqrt(effective_batch_size / 8)
```

## Technical Details

### S5 vs RNN

The key innovation is replacing recurrent layers with S5 (Simplified State Space) layers:

**Traditional RNN (RVT)**:
- Sequential processing with 'for' loops
- Hidden state passed step-by-step
- Limited parallelization

**S5 (This Work)**:
- Parallel scanning algorithm
- No sequential 'for' loops
- Efficient long-range dependencies
- Better computational efficiency

### Model Configurations

Two model sizes are available for each dataset:

| Config | Params | Gen1 mAP | 1 Mpx mAP | Speed |
|--------|--------|----------|-----------|-------|
| **Small** | ~25M | 46.6 | 46.5 | Faster |
| **Base** | ~40M | 47.7 | 47.8 | Better |

### Data Format

The model expects HDF5 files containing:
- **Event tensors**: Preprocessed event camera data
- **Bounding boxes**: Object detection annotations
- **Metadata**: Timestamps, labels, etc.

Raw event data must be preprocessed using the scripts in `ssms_event_cameras/RVT/scripts/genx/`.

## Hackathon Context

This project was developed as part of a hackathon focused on **event-based drone detection**. The scenario involves detecting fast-moving objects (including alien "Droplet" spacecraft) using event cameras that can capture motion at 40k FPS without motion blur.

For more details on the hackathon approach and alternative strategies, see:
- [docs/plan.md](docs/plan.md) - Original hackathon plan and lore
- [docs/event-based-drones-summary.md](docs/event-based-drones-summary.md) - Drone detection strategies
- [docs/ssms_event_cameras.md](docs/ssms_event_cameras.md) - Initial S5-ViT overview

## Performance Expectations

### Evaluation Results
Expected mAP scores on test sets:
- **Gen1 Base**: 47.7 mAP
- **Gen1 Small**: 46.6 mAP
- **1 Mpx Base**: 47.8 mAP
- **1 Mpx Small**: 46.5 mAP

### Hardware Requirements

**Minimum (Evaluation)**:
- 1x NVIDIA GPU with 16GB+ VRAM
- 32GB system RAM
- ~250GB storage for datasets

**Recommended (Training)**:
- 2x A100 80GB GPUs (for 1 Mpx)
- 1x A100 80GB GPU (for Gen1)
- 128GB+ system RAM
- NVMe SSD for dataset storage

## References

### Original Paper
```bibtex
@InProceedings{Zubic_2024_CVPR,
    author    = {Zubic, Nikola and Gehrig, Mathias and Scaramuzza, Davide},
    title     = {State Space Models for Event Cameras},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {5819-5828}
}
```

### Links
- **Paper**: [arXiv:2402.15584](https://arxiv.org/abs/2402.15584)
- **GitHub**: [uzh-rpg/ssms_event_cameras](https://github.com/uzh-rpg/ssms_event_cameras)
- **Poster**: [CVPR 2024 Poster](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/Zubic_CVPR24_poster.pdf)
- **Video**: [YouTube Presentation](https://www.youtube.com/watch?v=WRZZJn6Me9M)

### Code Acknowledgments
This project builds upon:
- [RVT](https://github.com/uzh-rpg/RVT) - Recurrent Vision Transformers
- [S4](https://github.com/state-spaces/s4) - Structured State Spaces (PyTorch)
- [S5](https://github.com/lindermanlab/S5) - Simplified State Space Layers (JAX)
- [S5 PyTorch](https://github.com/i404788/s5-pytorch) - S5 PyTorch port

## Nix Commands Quick Reference

| Command | Description |
|---------|-------------|
| `nix run .#info` | Show help and setup instructions |
| `nix run .#evaluate` | Run model evaluation (requires `DATA_DIR` and `CKPT_PATH`) |
| `nix run .#train` | Run model training (requires `DATA_DIR`) |
| `nix develop` | Enter development shell with all dependencies |
| `nix flake show` | Show available flake outputs |

Inside `nix develop` shell:
| Command | Description |
|---------|-------------|
| `s5-info` | Show setup instructions |
| `s5-evaluate` | Run evaluation script |
| `s5-train` | Run training script |

## Next Steps

- [x] Create `flake.nix` with all dependencies
- [x] Add `nix run` commands for evaluation and training
- [ ] Test evaluation with pre-trained checkpoints
- [ ] Verify GPU/CUDA support in Nix environment
- [ ] Document any Nix-specific configuration issues
- [ ] Test training pipeline (if GPU resources available)

## Contributing

This is a hackathon project focused on creating a reproducible Nix environment. Contributions welcome for:
- Improving the `flake.nix` configuration
- Adding helper scripts
- Documentation improvements
- Bug fixes

## License

This project follows the licensing of the original ssms_event_cameras repository. See `ssms_event_cameras/RVT/LICENSE` for details.
