# Platform Support Guide

This flake supports multiple platforms with platform-specific optimizations and limitations.

## Supported Platforms

| Platform | System String | GPU Acceleration | Status | Recommended Use |
|----------|--------------|------------------|--------|-----------------|
| **Linux x86-64** | `x86_64-linux` | CUDA 11.8 (NVIDIA) | ✅ **Full Support** | **Training & Evaluation** |
| **Linux ARM64** | `aarch64-linux` | CUDA 11.8 (NVIDIA Jetson) | ✅ Supported | Evaluation (if NVIDIA GPU) |
| **macOS Apple Silicon** | `aarch64-darwin` | MPS (Metal) | ⚠️ Limited | **Development/Testing Only** |
| **macOS Intel** | `x86_64-darwin` | CPU only | ⚠️ Limited | Development/Testing Only |

## Platform Details

### Linux (x86-64) - **RECOMMENDED**

**Your current platform!** ✅

#### Hardware You Have:
- **Platform:** Linux/NixOS
- **GPU:** NVIDIA GeForce GTX 1080
- **CUDA Support:** ✅ Yes (CUDA 11.8)

#### What Works:
- ✅ **Full GPU acceleration** via CUDA
- ✅ **Training** - Full training supported (but 1080 has 8GB VRAM, may need smaller batch sizes)
- ✅ **Evaluation** - All evaluation features
- ✅ **All dependencies** - Complete environment

#### Performance:
- **GTX 1080 (8GB VRAM):**
  - Can run small models with reduced batch sizes
  - For Gen4: Reduce batch size to 4-6 (vs default 12)
  - For Gen1: Reduce batch size to 4 (vs default 8)
  - Training: Possible but slower than A100
  - Evaluation: ✅ Works well

#### Example on Your System:
```bash
# Evaluation on Gen4 with reduced batch size for GTX 1080
DATA_DIR=/path/to/gen4 \
CKPT_PATH=/path/to/gen4_small.ckpt \
BATCH_SIZE=6 \
nix run .#evaluate

# Training on Gen1 (single GPU, smaller batch)
DATA_DIR=/path/to/gen1 \
DATASET=gen1 \
GPU_IDS=0 \
BATCH_SIZE_PER_GPU=4 \
nix run .#train
```

---

### macOS Apple Silicon (M1/M2/M3/M4) - LIMITED

**What you asked about!** 🍎

#### Hardware Characteristics:
- **Platform:** macOS (Darwin)
- **GPU:** Apple Silicon (Metal)
- **CUDA Support:** ❌ No (CUDA is NVIDIA-only)
- **Alternative:** MPS (Metal Performance Shaders)

#### What Works:
- ✅ **Development environment** - All Python packages install
- ✅ **Code editing/testing** - Can run code on CPU
- ⚠️ **Limited GPU acceleration** - MPS support in PyTorch
- ❌ **NO CUDA** - CUDA libraries are not available/installed

#### What Doesn't Work Well:
- ❌ **Training** - Too slow without CUDA, MPS support limited
- ⚠️ **Evaluation** - Possible but **very slow** (10-100x slower than CUDA)
- ⚠️ **Large models** - Memory constraints on unified memory
- ❌ **CUDA-specific features** - Not available

#### MPS vs CUDA Limitations:
1. **Performance:** MPS is 5-50x slower than CUDA for deep learning
2. **Compatibility:** Some PyTorch operations don't support MPS
3. **Memory:** Unified memory shared with system (can cause issues)
4. **Optimization:** S5-ViT models optimized for CUDA, not MPS

#### Installation Differences on macOS:
```bash
# On macOS, nix develop will:
# ✅ Skip CUDA Toolkit installation (not available)
# ✅ Install PyTorch with MPS support
# ✅ Install all Python packages
# ⚠️ Display warning about limited support
```

#### What the Info Shows on macOS M4:
```bash
nix run .#info

# Output:
# Platform: macOS (Apple Silicon)
# GPU Acceleration: MPS (Metal)
#
# ⚠️  NOTE: macOS users - This model is optimized for CUDA/Linux.
#     MPS acceleration on macOS may have limited support.
#     Performance will be significantly lower than on NVIDIA GPUs.
```

#### Recommended Workflow on macOS:
1. **Use for Development:**
   - Edit code
   - Run small tests on CPU
   - Develop preprocessing scripts
   - Analyze results

2. **Use Linux for Training/Eval:**
   - SSH to Linux server
   - Cloud GPU (Lambda Labs, Vast.ai)
   - University cluster
   - Your NixOS machine!

---

### Linux ARM64 (aarch64-linux)

#### Platform:
- **Devices:** NVIDIA Jetson (Nano, Xavier, Orin)
- **CUDA:** ✅ Available (Jetson has NVIDIA GPU)

#### What Works:
- ✅ **Evaluation** - Works with Jetson GPU
- ⚠️ **Training** - Slower than x86-64
- ✅ **Edge deployment** - Good for inference

#### Limitations:
- Slower than x86-64 for training
- Limited memory on some Jetson devices
- Some packages may need ARM-specific builds

---

## GPU Acceleration Comparison

| Platform | Technology | Relative Speed | PyTorch Support | Recommended |
|----------|-----------|----------------|-----------------|-------------|
| **NVIDIA GPU (Linux)** | CUDA 11.8 | **100%** (baseline) | ✅ Excellent | ✅ **YES** |
| **Apple Silicon (macOS)** | MPS (Metal) | **2-10%** | ⚠️ Limited | ❌ Dev only |
| **CPU (any platform)** | CPU only | **0.5-2%** | ✅ Always works | ❌ Too slow |

### Performance Expectations

**GTX 1080 (8GB VRAM) - Your Hardware:**
- Gen4 evaluation: ~5-10 FPS (with batch_size=6)
- Gen1 evaluation: ~8-15 FPS (with batch_size=4)
- Training Gen1: ~2-4 hours/epoch (vs ~30min on A100)

**M4 Max (96GB unified memory) - Hypothetical:**
- Gen4 evaluation: ~0.5-1 FPS (MPS) or 0.1-0.2 FPS (CPU)
- Gen1 evaluation: ~0.8-1.5 FPS (MPS) or 0.2-0.3 FPS (CPU)
- Training: Not practical (days per epoch)

**A100 80GB (reference):**
- Gen4 evaluation: ~50-80 FPS
- Gen1 evaluation: ~80-120 FPS
- Training: ~30-60 min/epoch

## Platform Detection

The flake automatically detects your platform:

```nix
# In flake.nix:
isLinux = builtins.match ".*-linux" system != null;
isDarwin = builtins.match ".*-darwin" system != null;
isAarch64 = builtins.match "aarch64-.*" system != null;

# Platform-specific packages:
++ pkgs.lib.optionals isLinux [ pkgs.cudaPackages.cudatoolkit ];
```

## Testing Platform Support

```bash
# Check which platform you're on
nix run .#info

# On Linux (your system):
# Platform: Linux
# GPU Acceleration: CUDA 11.8

# On macOS M4:
# Platform: macOS (Apple Silicon)
# GPU Acceleration: MPS (Metal)
```

## Cross-Platform Development Workflow

### Scenario: Develop on MacBook M4, Train on Linux NixOS

1. **On macOS M4 (Development):**
   ```bash
   # Clone and develop
   git clone <repo>
   nix develop

   # Edit code, run small tests on CPU
   python ssms_event_cameras/RVT/validation.py \
     dataset=gen1 \
     dataset.path=/path/to/small_sample \
     checkpoint=/path/to/checkpoint \
     hardware.gpus=-1 \
     batch_size.eval=1
   ```

2. **Push to Git:**
   ```bash
   git add .
   git commit -m "Update model config"
   git push
   ```

3. **On Linux NixOS (Training/Eval):**
   ```bash
   # Pull and run with GPU
   git pull
   nix run .#evaluate  # or nix run .#train
   ```

## FAQ

### Q: Can I train on macOS M4?
**A:** Technically yes, but **not recommended**. It will be 20-100x slower than on your GTX 1080.

### Q: Will MPS acceleration help on macOS?
**A:** Slightly. MPS can give 2-5x speedup over CPU, but still 10-50x slower than CUDA.

### Q: Should I buy a Mac for ML?
**A:** Not for training. Mac is great for development, but for actual ML training you need NVIDIA CUDA.

### Q: My GTX 1080 has only 8GB VRAM. Is that enough?
**A:** Yes for evaluation and small model training! Just reduce batch sizes:
- Eval: batch_size=4-6 instead of 12
- Training: batch_size=3-4 per GPU instead of 6-8

### Q: Can I use both my Linux and macOS machines?
**A:** ✅ **Yes!** Perfect workflow:
- **Develop on Mac** - Code, test small samples, visualize results
- **Train on Linux** - Full training and evaluation with GPU

### Q: What if I don't have an NVIDIA GPU?
**Options:**
1. **Cloud GPU:** Rent GPU time (Lambda Labs, Vast.ai, RunPod)
2. **University cluster:** If you have access
3. **Google Colab:** Free tier has limited GPU time
4. **CPU-only testing:** Very slow but works for debugging

## Recommendations

### ✅ Recommended Configurations

1. **Best: Linux + NVIDIA GPU**
   - Your current setup (NixOS + GTX 1080) ✅
   - Full support, good performance

2. **Development: macOS + Remote Linux**
   - Code on Mac M4
   - Train on your Linux NixOS machine via SSH

3. **Budget: Linux + Cloud GPU**
   - Develop on any platform
   - Rent GPU time when needed ($0.50-2/hour)

### ❌ Not Recommended

1. **Training on macOS only**
   - Too slow for practical use
   - MPS support limited

2. **CPU-only for large models**
   - Will take days/weeks
   - Only for small-scale testing

## Summary for Your Use Case

**You (Linux NixOS + GTX 1080):**
- ✅ **Perfect setup for this project**
- ✅ Can evaluate and train (with adjusted batch sizes)
- ✅ Full CUDA acceleration
- ✅ All features work

**Hypothetical M4 MacBook Pro:**
- ⚠️ **Good for development**
- ❌ **Not suitable for training**
- ⚠️ **Evaluation possible but slow**
- 💡 **Best used alongside your Linux machine**

**Recommendation:**
- Use your **NixOS + GTX 1080** for actual ML work ✅
- If you get a Mac, use it for development and SSH to your Linux box
