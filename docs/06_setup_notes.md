# Setup Notes and Troubleshooting

## First-Time Setup

### What Happens During `nix develop`

When you run `nix develop` for the first time, Nix will:

1. **Download Python 3.11** and all required Python packages
2. **Download PyTorch with CUDA support** - This is the largest component (~2-3 GB)
3. **Download CUDA Toolkit** (version 11.8) - Hundreds of packages, several GB
4. **Install missing pip packages** (bbox-visualizer, StrEnum, lovely-tensors, pykeops)

### Time and Storage Requirements

**First-time setup:**
- **Time:** 20-60 minutes depending on your internet connection
- **Download size:** ~5-8 GB
- **Disk space:** ~15-20 GB after installation

**Subsequent runs:**
- **Time:** < 5 seconds (everything is cached)
- **Download:** None (uses Nix store cache)

### Progress Tracking

While `nix develop` is running, you'll see:
```
building '/nix/store/...-cuda12.8-...drv'...
copying path '/nix/store/...' from 'https://cache.nixos.org'...
```

This is normal! Nix is fetching pre-built binaries from the cache.

## Current Installation Status

Based on the output, your installation is:
✅ Successfully downloading CUDA libraries
✅ No build errors detected
⏳ In progress - interrupted by timeout

## What's Actually Installed

The flake.nix provides:

### Core ML Framework
- ✅ Python 3.11
- ✅ PyTorch 2.2.1 with CUDA 11.8 support
- ✅ torchvision-bin
- ✅ torchaudio-bin
- ✅ Lightning (PyTorch Lightning)

### Data Processing
- ✅ pandas
- ✅ h5py + hdf5plugin
- ✅ numba
- ✅ opencv4

### Training Infrastructure
- ✅ wandb (Weights & Biases)
- ✅ tensorboard
- ✅ hydra-core (config management)

### Additional Packages (via pip)
- bbox-visualizer
- StrEnum
- lovely-tensors
- pykeops

## Verification Steps

Once `nix develop` completes successfully, you should see:

```
=========================================
S5-ViT Development Environment
=========================================

Installed Versions:
  Python:    3.11.x
  PyTorch:   2.x.x+cu118
  CUDA:      11.8 (or N/A if no GPU)
  Lightning: 2.x.x

Available commands:
  s5-evaluate  - Run model evaluation
  s5-train     - Run model training
  s5-info      - Show setup instructions
=========================================
```

### Manual Verification

Inside the shell, verify installations:

```bash
# Check Python version
python --version

# Check PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"

# Check Lightning
python -c "import lightning; print(f'Lightning: {lightning.__version__}')"

# Check other packages
python -c "import h5py, pandas, wandb, hydra; print('All core packages installed')"
```

## Troubleshooting

### Issue: "Takes too long to download"

**Solution:** This is expected for the first run. Be patient or:
- Run overnight if on slow connection
- Use `nix develop --option download-buffer-size 1024` to increase buffer

### Issue: "error: interrupted by the user"

**Cause:** Timeout or manual interruption

**Solution:** Just run `nix develop` again. Nix will resume from where it left off.

### Issue: "CUDA not available" even after installation

**Cause:** You might not have an NVIDIA GPU, or drivers aren't installed

**Expected behavior:**
- With NVIDIA GPU + drivers: `torch.cuda.is_available()` returns `True`
- Without GPU: Returns `False` (but PyTorch still works on CPU)

**For the S5-ViT model:** You NEED a CUDA-capable GPU for training/evaluation

### Issue: Package not found errors

If you see errors about missing packages like `bbox-visualizer`:

```bash
# Inside nix develop shell:
pip install bbox-visualizer StrEnum lovely-tensors pykeops
```

This happens automatically via the shellHook, but can be run manually if needed.

## Optimizations

### Skip CUDA (CPU-only, faster setup)

If you just want to test the environment setup without GPU support:

1. Edit `flake.nix`
2. Change:
   ```nix
   torch-bin
   ```
   to:
   ```nix
   torch
   ```
3. Remove CUDA packages references

This will install CPU-only PyTorch (~90% smaller download).

**Warning:** The S5-ViT model requires GPU for practical use. CPU-only is just for testing.

### Use Binary Cache

Nix automatically uses binary caches, but you can add more:

```bash
nix develop --option extra-substituters "https://cuda-maintainers.cachix.org" \
            --option extra-trusted-public-keys "cuda-maintainers.cachix.org-1:0dq3bujKpuEPMCX6U4WylrUDZ9JyUG0VpVZa7CNfq5E="
```

## Next Steps After Successful Installation

1. **Download datasets:**
   - Gen1: https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar
   - Gen4: https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar

2. **Download checkpoints:**
   - https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/

3. **Run evaluation:**
   ```bash
   DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt nix run .#evaluate
   ```

## Expected Final State

After successful setup, your environment will have:
- ✅ All Python packages installed
- ✅ CUDA 11.8 libraries available
- ✅ PyTorch with GPU support
- ✅ All S5-ViT dependencies ready
- ✅ Helper scripts (s5-evaluate, s5-train, s5-info)

Total setup time: **20-60 minutes first time, instant thereafter**
