# State Space Models for Event Cameras (S5-ViT)

This document provides a guide to setting up and running the S5-ViT model from the paper "State Space Models for Event Cameras", with a focus on creating a reproducible environment using Nix.

This project is a successor to RVT, replacing the recurrent (RNN) backbone with a more advanced State Space Model (S5) for sequence modeling, while reusing much of the underlying RVT codebase for training and data handling.

## 1. Input and Output

-   **Input:** The model takes pre-processed event camera data stored in HDF5 (`.h5`) files. The data loaders expect sequences of event tensors, along with bounding box annotations for training and evaluation.

-   **Output:** The model is an object detector. Its output consists of predicted bounding boxes, the associated class labels (e.g., `car`, `pedestrian`), and a confidence score for each detection.

## 2. Datasets

The S5-ViT model uses the exact same datasets and data format as its predecessor, RVT.

-   **Official Datasets:** The model is trained and evaluated on the **Prophesee GEN1** and **GEN4 (1Mpx)** automotive detection datasets. The authors provide links to the required pre-processed HDF5 versions of this data.
-   **Using the DAVIS Dataset:** As with RVT, the raw data from `https://rpg.ifi.uzh.ch/davis_data.html` is **not directly compatible**. To use this or any other custom dataset, you must first perform two critical steps:
    1.  **Manual Annotation:** Create bounding box labels for your raw data.
    2.  **Preprocessing:** Use or adapt the preprocessing scripts from the underlying RVT framework to convert your raw event streams and annotations into the HDF5 format that the model's data loaders expect.

For initial verification, using the official pre-processed datasets is strongly recommended.

## 3. Setup Instructions

The setup process is very similar to RVT.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/uzh-rpg/ssms_event_cameras.git
    cd ssms_event_cameras
    ```
2.  **Download Data & Checkpoints:** From the official `README.md`, download the pre-processed `Gen1` or `1Mpx (Gen4)` dataset and the desired pre-trained S5-ViT model checkpoint (`.ckpt`).
3.  **Set up Environment:** Use Nix to activate the development shell by running `nix develop` in the repository root.
4.  **Run Evaluation/Training:** Use the `python` commands provided in the `README.md` to run evaluation or training. Note that the scripts are located in the `RVT/` subdirectory, highlighting the shared codebase.

## 4. Sample `flake.nix`

This `flake.nix` file defines a complete, reproducible development environment with the specific Python 3.11, PyTorch 2.2, and CUDA dependencies required to run S5-ViT.

Save this code as `flake.nix` in the root of the `ssms_event_cameras` repository and run `nix develop` to enter the environment.

```nix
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
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
          config.cudaSupport = true;
        };

        # Python 3.11 as specified in the README
        python = pkgs.python311;

        # List of python packages from the conda/pip instructions
        python-packages = with pkgs.python3Packages; [
          (pytorch-bin.override {
            cudaSupport = true;
            cudaVersion = "11.8"; # As specified
          })
          torchvision-bin
          torchaudio-bin
          lightning
          wandb
          pandas
          plotly
          opencv
          tabulate
          pycocotools
          bbox-visualizer
          strenum
          hydra-core
          einops
          torchdata
          tqdm
          numba
          h5py
          hdf5plugin
          lovely-tensors
          tensorboard-x
          pykeops # Handles symbolic matrices
          scikit-learn
        ];
      in
      {
        devShells.default = pkgs.mkShell {
          name = "s5-vit-shell";

          packages = [
            pkgs.git
            pkgs.cudaPackages.cudatoolkit
            python
          ] ++ python-packages;

          shellHook = ''
            echo "--- S5-ViT Development Environment ---"
            echo "Python 3.11 with PyTorch 2.2.1 and CUDA 11.8"
            echo ""
            echo "To run evaluation on the Gen4 test set with the small model:"
            echo ""
            echo "export DATA_DIR=/path/to/your/gen4/dataset"
            echo "export CKPT_PATH=/path/to/your/s5-vit-small-gen4.ckpt"
            echo ""
            echo 'python RVT/validation.py dataset=gen4 dataset.path=$DATA_DIR checkpoint=$CKPT_PATH use_test_set=1 hardware.gpus=0 +experiment/gen4="small.yaml" batch_size.eval=12'
            echo "--------------------------------------"

            # Add the project and RVT sub-directory to PYTHONPATH to help with imports
            export PYTHONPATH=$PWD:$PWD/RVT:$PYTHONPATH
          '';
        };
      });
}
```
