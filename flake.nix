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
          hydra-core
          einops
          torchdata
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
          echo "  nix run .#evaluate  - Run model evaluation"
          echo "  nix run .#train     - Run model training"
          echo "  nix run .#info      - Show this help message"
          echo "  nix develop         - Enter development shell"
          echo ""
          echo "Quick Start:"
          echo ""
          echo "1. Download datasets and checkpoints:"
          echo "   Gen1:  https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar"
          echo "   Gen4:  https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar"
          echo ""
          echo "2. Download pre-trained checkpoints:"
          echo "   https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/"
          echo ""
          echo "3. Run evaluation:"
          echo "   DATA_DIR=/path/to/gen4 CKPT_PATH=/path/to/gen4_small.ckpt nix run .#evaluate"
          echo ""
          echo "4. Run training:"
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
            info-script
          ] ++ python-packages
            # Only include CUDA toolkit on Linux
            ++ pkgs.lib.optionals isLinux [ pkgs.cudaPackages.cudatoolkit ];

          shellHook = ''
            # Add the project and RVT sub-directory to PYTHONPATH to help with imports
            export PYTHONPATH=${pythonPath}:$PYTHONPATH

            # Install pip packages that aren't in nixpkgs
            # Only install if not already present
            if ! python -c "import bbox_visualizer" 2>/dev/null; then
              echo "Installing missing pip packages..."
              pip install --quiet --no-warn-script-location wandb plotly bbox-visualizer StrEnum lovely-tensors pykeops 2>/dev/null || true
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
            echo "  s5-evaluate  - Run model evaluation"
            echo "  s5-train     - Run model training"
            echo "  s5-info      - Show setup instructions"
            echo ""
            echo "Run 's5-info' for detailed usage instructions"
            echo "========================================="
          '';
        };
      });
}
