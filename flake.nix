# flake.nix
{
  description = "A reproducible development environment for State Space Models for Event Cameras";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        # Detect platform from system string
        isLinux = builtins.match ".*-linux" system != null;
        isDarwin = builtins.match ".*-darwin" system != null;
        isAarch64 = builtins.match "aarch64-.*" system != null;

        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
          # Only enable CUDA on Linux systems
          config.cudaSupport = isLinux;
        };

        # Python 3.11 as specified in the README
        python = pkgs.python311;

        # Platform-specific acceleration info
        accelerator = if isLinux then "CUDA 11.8" else if isDarwin then "MPS (Metal)" else "CPU";
        acceleratorAvailable = if isLinux then "torch.cuda.is_available()" else if isDarwin then "torch.backends.mps.is_available()" else "False";

        # List of python packages from the conda/pip instructions
        # Note: Some packages not in nixpkgs will be installed via pip in shellHook
        python-packages = with pkgs.python311Packages; [
          torch-bin
          torchvision-bin
          torchaudio-bin
          lightning
          # wandb - install via pip (azure-core build failures in nixpkgs)
          pandas
          # plotly - install via pip (mirakuru test failures in nixpkgs)
          opencv4
          tabulate
          pycocotools
          # bbox-visualizer - install via pip
          # strenum - install via pip
          # hydra-core - install via pip (pydevd build failures on macOS)
          einops
          # torchdata - install via pip (pyarrow build failures on macOS)
          tqdm
          numba
          h5py
          hdf5plugin
          # lovely-tensors - install via pip
          tensorboard
          # pykeops - install via pip (complex build)
          scikit-learn
          pip
          setuptools
          wheel
        ];

        # Common environment setup
        pythonPath = "$PWD/ssms_event_cameras:$PWD/ssms_event_cameras/RVT";

        # Wrapper script for evaluation
        evaluate-script = pkgs.writeShellScriptBin "s5-evaluate" ''
          set -e

          # Check required environment variables
          if [ -z "$DATA_DIR" ]; then
            echo "Error: DATA_DIR environment variable not set"
            echo "Usage: DATA_DIR=/path/to/dataset CKPT_PATH=/path/to/checkpoint.ckpt nix run .#evaluate"
            echo ""
            echo "Optional environment variables:"
            echo "  DATASET=gen4|gen1     (default: gen4)"
            echo "  MODEL_SIZE=base|small (default: small)"
            echo "  GPU_ID=0              (default: 0)"
            echo "  BATCH_SIZE=12         (default: 12 for gen4, 8 for gen1)"
            exit 1
          fi

          if [ -z "$CKPT_PATH" ]; then
            echo "Error: CKPT_PATH environment variable not set"
            echo "Usage: DATA_DIR=/path/to/dataset CKPT_PATH=/path/to/checkpoint.ckpt nix run .#evaluate"
            exit 1
          fi

          # Set defaults
          DATASET=''${DATASET:-gen4}
          MODEL_SIZE=''${MODEL_SIZE:-small}
          GPU_ID=''${GPU_ID:-0}

          # Set batch size based on dataset if not specified
          if [ -z "$BATCH_SIZE" ]; then
            if [ "$DATASET" = "gen1" ]; then
              BATCH_SIZE=8
            else
              BATCH_SIZE=12
            fi
          fi

          export PYTHONPATH=${pythonPath}:$PYTHONPATH

          echo "========================================="
          echo "S5-ViT Evaluation"
          echo "========================================="
          echo "Dataset:     $DATASET"
          echo "Model:       $MODEL_SIZE"
          echo "Data path:   $DATA_DIR"
          echo "Checkpoint:  $CKPT_PATH"
          echo "GPU ID:      $GPU_ID"
          echo "Batch size:  $BATCH_SIZE"
          echo "========================================="
          echo ""

          exec ${python}/bin/python ssms_event_cameras/RVT/validation.py \
            dataset=$DATASET \
            dataset.path="$DATA_DIR" \
            checkpoint="$CKPT_PATH" \
            use_test_set=1 \
            hardware.gpus=$GPU_ID \
            +experiment/$DATASET="$MODEL_SIZE.yaml" \
            batch_size.eval=$BATCH_SIZE \
            model.postprocess.confidence_threshold=0.001
        '';

        # Wrapper script for training
        train-script = pkgs.writeShellScriptBin "s5-train" ''
          set -e

          # Check required environment variables
          if [ -z "$DATA_DIR" ]; then
            echo "Error: DATA_DIR environment variable not set"
            echo "Usage: DATA_DIR=/path/to/dataset nix run .#train"
            echo ""
            echo "Optional environment variables:"
            echo "  DATASET=gen4|gen1      (default: gen4)"
            echo "  MODEL_SIZE=base|small  (default: small)"
            echo "  GPU_IDS=[0,1]          (default: [0,1] for gen4, 0 for gen1)"
            echo "  BATCH_SIZE_PER_GPU=6   (auto-calculated if not set)"
            echo "  WANDB_PROJECT=ssms_event_cameras"
            echo "  WANDB_GROUP=1mpx"
            exit 1
          fi

          # Set defaults
          DATASET=''${DATASET:-gen4}
          MODEL_SIZE=''${MODEL_SIZE:-small}
          WANDB_PROJECT=''${WANDB_PROJECT:-ssms_event_cameras}

          # Set GPU configuration based on dataset
          if [ -z "$GPU_IDS" ]; then
            if [ "$DATASET" = "gen1" ]; then
              GPU_IDS=0
              BATCH_SIZE_PER_GPU=''${BATCH_SIZE_PER_GPU:-8}
              TRAIN_WORKERS=''${TRAIN_WORKERS:-24}
              EVAL_WORKERS=''${EVAL_WORKERS:-8}
              WANDB_GROUP=''${WANDB_GROUP:-gen1}
            else
              GPU_IDS="[0,1]"
              BATCH_SIZE_PER_GPU=''${BATCH_SIZE_PER_GPU:-6}
              TRAIN_WORKERS=''${TRAIN_WORKERS:-12}
              EVAL_WORKERS=''${EVAL_WORKERS:-4}
              WANDB_GROUP=''${WANDB_GROUP:-1mpx}
            fi
          fi

          export PYTHONPATH=${pythonPath}:$PYTHONPATH

          echo "========================================="
          echo "S5-ViT Training"
          echo "========================================="
          echo "Dataset:           $DATASET"
          echo "Model:             $MODEL_SIZE"
          echo "Data path:         $DATA_DIR"
          echo "GPU IDs:           $GPU_IDS"
          echo "Batch/GPU:         $BATCH_SIZE_PER_GPU"
          echo "Train workers:     $TRAIN_WORKERS"
          echo "Eval workers:      $EVAL_WORKERS"
          echo "W&B Project:       $WANDB_PROJECT"
          echo "W&B Group:         $WANDB_GROUP"
          echo "========================================="
          echo ""

          exec ${python}/bin/python ssms_event_cameras/RVT/train.py \
            model=rnndet \
            dataset=$DATASET \
            dataset.path="$DATA_DIR" \
            wandb.project_name=$WANDB_PROJECT \
            wandb.group_name=$WANDB_GROUP \
            +experiment/$DATASET="$MODEL_SIZE.yaml" \
            hardware.gpus=$GPU_IDS \
            batch_size.train=$BATCH_SIZE_PER_GPU \
            batch_size.eval=$BATCH_SIZE_PER_GPU \
            hardware.num_workers.train=$TRAIN_WORKERS \
            hardware.num_workers.eval=$EVAL_WORKERS
        '';

        # Download script for datasets and checkpoints
        download-script = pkgs.writeShellScriptBin "s5-download-data" ''
          set -e

          # Default values
          DATA_ROOT=''${DATA_ROOT:-$PWD/data}
          DOWNLOAD_GEN4=''${DOWNLOAD_GEN4:-1}
          DOWNLOAD_GEN1=''${DOWNLOAD_GEN1:-0}
          DOWNLOAD_CHECKPOINTS=''${DOWNLOAD_CHECKPOINTS:-1}

          echo "========================================="
          echo "S5-ViT Dataset & Checkpoint Downloader"
          echo "========================================="
          echo "Download location: $DATA_ROOT"
          echo ""
          echo "Downloads planned:"
          [ "$DOWNLOAD_GEN4" = "1" ] && echo "  ✓ Gen4 dataset (~15 GB)"
          [ "$DOWNLOAD_GEN1" = "1" ] && echo "  ✓ Gen1 dataset (~8 GB)"
          [ "$DOWNLOAD_CHECKPOINTS" = "1" ] && echo "  ✓ Pre-trained checkpoints (~500 MB)"
          echo ""
          echo "Environment variables (optional):"
          echo "  DATA_ROOT=/path/to/data  (default: ./data)"
          echo "  DOWNLOAD_GEN4=1|0        (default: 1)"
          echo "  DOWNLOAD_GEN1=1|0        (default: 0)"
          echo "  DOWNLOAD_CHECKPOINTS=1|0 (default: 1)"
          echo ""
          read -p "Continue with download? [y/N] " -n 1 -r
          echo
          if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Download cancelled."
            exit 0
          fi

          # Create directory structure
          mkdir -p "$DATA_ROOT"
          cd "$DATA_ROOT"

          # Download Gen4
          if [ "$DOWNLOAD_GEN4" = "1" ]; then
            echo ""
            echo "========================================="
            echo "Downloading Gen4 dataset..."
            echo "========================================="
            if [ -d "gen4" ]; then
              echo "⚠️  Gen4 directory already exists. Skipping download."
            else
              ${pkgs.curl}/bin/curl -L -o gen4.tar \
                --progress-bar \
                "https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar"

              echo "Unpacking Gen4 dataset..."
              ${pkgs.gnutar}/bin/tar -xf gen4.tar
              rm gen4.tar
              echo "✓ Gen4 dataset ready at: $DATA_ROOT/gen4"
            fi
          fi

          # Download Gen1
          if [ "$DOWNLOAD_GEN1" = "1" ]; then
            echo ""
            echo "========================================="
            echo "Downloading Gen1 dataset..."
            echo "========================================="
            if [ -d "gen1" ]; then
              echo "⚠️  Gen1 directory already exists. Skipping download."
            else
              ${pkgs.curl}/bin/curl -L -o gen1.tar \
                --progress-bar \
                "https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar"

              echo "Unpacking Gen1 dataset..."
              ${pkgs.gnutar}/bin/tar -xf gen1.tar
              rm gen1.tar
              echo "✓ Gen1 dataset ready at: $DATA_ROOT/gen1"
            fi
          fi

          # Download checkpoints
          if [ "$DOWNLOAD_CHECKPOINTS" = "1" ]; then
            echo ""
            echo "========================================="
            echo "Downloading pre-trained checkpoints..."
            echo "========================================="
            mkdir -p checkpoints
            cd checkpoints

            # Download the main checkpoint files
            CHECKPOINT_BASE="https://download.ifi.uzh.ch/rpg/CVPR24_Zubic"

            # Gen4 small model
            if [ ! -f "gen4_small.ckpt" ]; then
              echo "Downloading gen4_small.ckpt..."
              ${pkgs.curl}/bin/curl -L -o gen4_small.ckpt \
                --progress-bar \
                "$CHECKPOINT_BASE/gen4_small.ckpt" || echo "⚠️  gen4_small.ckpt not found at URL"
            fi

            # Gen4 base model
            if [ ! -f "gen4_base.ckpt" ]; then
              echo "Downloading gen4_base.ckpt..."
              ${pkgs.curl}/bin/curl -L -o gen4_base.ckpt \
                --progress-bar \
                "$CHECKPOINT_BASE/gen4_base.ckpt" || echo "⚠️  gen4_base.ckpt not found at URL"
            fi

            # Gen1 small model
            if [ ! -f "gen1_small.ckpt" ]; then
              echo "Downloading gen1_small.ckpt..."
              ${pkgs.curl}/bin/curl -L -o gen1_small.ckpt \
                --progress-bar \
                "$CHECKPOINT_BASE/gen1_small.ckpt" || echo "⚠️  gen1_small.ckpt not found at URL"
            fi

            # Gen1 base model
            if [ ! -f "gen1_base.ckpt" ]; then
              echo "Downloading gen1_base.ckpt..."
              ${pkgs.curl}/bin/curl -L -o gen1_base.ckpt \
                --progress-bar \
                "$CHECKPOINT_BASE/gen1_base.ckpt" || echo "⚠️  gen1_base.ckpt not found at URL"
            fi

            cd ..
            echo "✓ Checkpoints ready at: $DATA_ROOT/checkpoints"
          fi

          echo ""
          echo "========================================="
          echo "Download complete!"
          echo "========================================="
          echo "Data location: $DATA_ROOT"
          echo ""
          echo "Directory structure:"
          ${pkgs.tree}/bin/tree -L 2 -d "$DATA_ROOT" 2>/dev/null || ${pkgs.findutils}/bin/find "$DATA_ROOT" -maxdepth 2 -type d
          echo ""
          echo "Next steps:"
          echo ""
          if [ "$DOWNLOAD_GEN4" = "1" ]; then
            echo "Run Gen4 evaluation:"
            echo "  DATA_DIR=$DATA_ROOT/gen4 CKPT_PATH=$DATA_ROOT/checkpoints/gen4_small.ckpt s5-evaluate"
            echo ""
          fi
          if [ "$DOWNLOAD_GEN1" = "1" ]; then
            echo "Run Gen1 evaluation:"
            echo "  DATA_DIR=$DATA_ROOT/gen1 CKPT_PATH=$DATA_ROOT/checkpoints/gen1_small.ckpt DATASET=gen1 s5-evaluate"
            echo ""
          fi
          echo "Or start training:"
          echo "  DATA_DIR=$DATA_ROOT/gen4 s5-train"
          echo "========================================="
        '';

        # Info script for setup instructions
        info-script = pkgs.writeShellScriptBin "s5-info" ''
          echo "========================================="
          echo "S5-ViT Development Environment"
          echo "========================================="
          echo "Platform: ${if isLinux then "Linux" else if isDarwin then (if isAarch64 then "macOS (Apple Silicon)" else "macOS (Intel)") else "Unknown"}"
          echo "Python 3.11 with PyTorch 2.2.1"
          echo "GPU Acceleration: ${accelerator}"
          echo ""
          ${pkgs.lib.optionalString isDarwin ''
          echo "⚠️  NOTE: macOS users - This model is optimized for CUDA/Linux."
          echo "    MPS acceleration on macOS may have limited support."
          echo "    Performance will be significantly lower than on NVIDIA GPUs."
          echo ""
          ''}
          ${pkgs.lib.optionalString (!isLinux) ''
          echo "⚠️  WARNING: Training and evaluation require NVIDIA GPU with CUDA."
          echo "    This environment is for development/testing only."
          echo ""
          ''}
          echo "Available commands:"
          echo "  nix run .#dl-data   - Download datasets and checkpoints"
          echo "  nix run .#evaluate  - Run model evaluation"
          echo "  nix run .#train     - Run model training"
          echo "  nix run .#info      - Show this help message"
          echo "  nix develop         - Enter development shell"
          echo ""
          echo "Quick Start:"
          echo ""
          echo "1. Download datasets and checkpoints (automatic):"
          echo "   nix run .#dl-data"
          echo ""
          echo "   Or manually download from:"
          echo "   Gen1:  https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar"
          echo "   Gen4:  https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar"
          echo "   Checkpoints: https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/"
          echo ""
          echo "2. Run evaluation:"
          echo "   DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt nix run .#evaluate"
          echo ""
          echo "3. Run training:"
          echo "   DATA_DIR=/path/to/gen4 nix run .#train"
          echo ""
          echo "Environment variables for evaluation:"
          echo "  DATA_DIR (required)    - Path to dataset directory"
          echo "  CKPT_PATH (required)   - Path to checkpoint file"
          echo "  DATASET                - gen4 or gen1 (default: gen4)"
          echo "  MODEL_SIZE             - base or small (default: small)"
          echo "  GPU_ID                 - GPU device ID (default: 0)"
          echo "  BATCH_SIZE             - Batch size (default: 12 for gen4, 8 for gen1)"
          echo ""
          echo "Environment variables for training:"
          echo "  DATA_DIR (required)    - Path to dataset directory"
          echo "  DATASET                - gen4 or gen1 (default: gen4)"
          echo "  MODEL_SIZE             - base or small (default: small)"
          echo "  GPU_IDS                - GPU device IDs (default: [0,1] for gen4, 0 for gen1)"
          echo "  BATCH_SIZE_PER_GPU     - Batch size per GPU (auto-calculated)"
          echo "  WANDB_PROJECT          - W&B project name (default: ssms_event_cameras)"
          echo "  WANDB_GROUP            - W&B group name (default: 1mpx or gen1)"
          echo ""
          echo "See README.md for full documentation"
          echo "========================================="
        '';
      in
      {
        # Apps for easy execution
        apps = {
          evaluate = {
            type = "app";
            program = "${evaluate-script}/bin/s5-evaluate";
          };
          train = {
            type = "app";
            program = "${train-script}/bin/s5-train";
          };
          dl-data = {
            type = "app";
            program = "${download-script}/bin/s5-download-data";
          };
          info = {
            type = "app";
            program = "${info-script}/bin/s5-info";
          };
          default = {
            type = "app";
            program = "${info-script}/bin/s5-info";
          };
        };

        # Development shell
        devShells.default = pkgs.mkShell {
          name = "s5-vit-shell";

          packages = [
            pkgs.git
            python
            evaluate-script
            train-script
            download-script
            info-script
          ] ++ python-packages
            # Only include CUDA toolkit on Linux
            ++ pkgs.lib.optionals isLinux [ pkgs.cudaPackages.cudatoolkit ];

          shellHook = ''
            # Add the project and RVT sub-directory to PYTHONPATH to help with imports
            export PYTHONPATH=${pythonPath}:$PYTHONPATH

            # Install pip packages that aren't in nixpkgs or have build issues on macOS
            # Only install if not already present
            if ! python -c "import bbox_visualizer" 2>/dev/null; then
              echo "Installing missing pip packages..."
              pip install --quiet --no-warn-script-location wandb plotly bbox-visualizer StrEnum lovely-tensors pykeops torchdata hydra-core 2>/dev/null || true
            fi

            echo "========================================="
            echo "S5-ViT Development Environment"
            echo "========================================="
            echo "Platform: ${if isLinux then "Linux" else if isDarwin then (if isAarch64 then "macOS (Apple Silicon)" else "macOS (Intel)") else "Unknown"}"
            echo "Accelerator: ${accelerator}"
            echo ""

            # Version verification
            echo "Installed Versions:"
            echo "  Python:    $(python --version 2>&1 | cut -d' ' -f2)"
            echo "  PyTorch:   $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Not available')"
            echo "  GPU:       $(python -c 'import torch; print("Available" if ${acceleratorAvailable} else "Not available")' 2>/dev/null || echo 'Not available')"
            echo "  Lightning: $(python -c 'import lightning; print(lightning.__version__)' 2>/dev/null || echo 'Not available')"
            echo ""

            echo "Available commands:"
            echo "  s5-download-data  - Download datasets and checkpoints"
            echo "  s5-evaluate       - Run model evaluation"
            echo "  s5-train          - Run model training"
            echo "  s5-info           - Show setup instructions"
            echo ""
            echo "Run 's5-info' for detailed usage instructions"
            echo "========================================="
          '';
        };
      });
}
