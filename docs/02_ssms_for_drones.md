# Plan: Adapting S5-ViT for Drone Detection

This document outlines a concrete plan to fine-tune the State Space Model for Event Cameras (S5-ViT) to detect drones for the Sensofusion hackathon challenge.

## 1. Objective

The goal is to perform **transfer learning**: take the powerful, pre-trained S5-ViT model, which is an expert in detecting automotive objects, and re-train it to become an expert at detecting fast-moving aerial drones from event camera data.

## 2. The Key Challenge: Domain Shift

The S5-ViT model was pre-trained on ground-level automotive scenes (cars, pedestrians on roads). Your task involves aerial drones, which have fundamental differences:
-   **Appearance:** Drones have different shapes and thermal signatures than cars.
-   **Motion:** Aerial motion is less constrained than ground-vehicle motion.
-   **Backgrounds:** The background will primarily be sky or foliage, not asphalt and buildings.

Because of this **domain shift**, the pre-trained model will not work out-of-the-box. We must fine-tune it on a new, relevant dataset.

## 3. The Plan: A Phased Approach

This plan is broken into three distinct phases. **Phase 1 is the most critical and time-consuming.**

### Phase 1: Data Acquisition & Preparation

This is the foundation of the project. The model is only as good as the data it's trained on.

**1.1. Data Collection**
-   **Action:** Acquire the raw event camera dataset captured with the UE-39B0XCP-E camera, as specified in your project plan. This will likely consist of `.raw` or ROS `.bag` files.

**1.2. Data Annotation (Manual Labor)**
-   **Challenge:** Your raw data has no labels. You must create them.
-   **Action:** Use a dedicated annotation tool to draw bounding boxes around every drone in the video sequences.
-   **Recommended Tool:** **[CVAT (Computer Vision Annotation Tool)](https://github.com/cvat-ai/cvat)**. It is open-source, web-based, supports team collaboration, and can export annotations in many formats, including the **COCO format**, which is a good standard to use.
-   **Output:** A set of annotation files (e.g., one JSON file in COCO format) that links image frames to bounding box coordinates and class labels (e.g., `"class": "drone"`).

**1.3. Data Preprocessing (Coding Task)**
-   **Challenge:** The S5-ViT model requires data in a specific HDF5 (`.h5`) format. You must convert your raw data and annotations into this format.
-   **Action:** Adapt the existing preprocessing scripts within the `ssms_event_cameras` or underlying `RVT` repository.
    1.  Modify the data loading part of the script to read your raw event files.
    2.  Modify the annotation parsing part to read your new COCO-format annotation files.
    3.  Run the script to generate the HDF5 files.
-   **Output:** A directory of `.h5` files ready for the model.

**1.4. Create Dataset Splits**
-   **Action:** Divide your generated HDF5 files into three subdirectories: `train`, `val`, and `test`. A standard 80/10/10 split is a good starting point.

### Phase 2: Model Fine-Tuning

With the data prepared, you can now re-train the model.

**2.1. Environment Setup**
-   **Action:** Use the `flake.nix` file from `ssms_event_cameras.md` to create the reproducible Nix development environment. Run `nix develop`.

**2.2. Configuration Modification (Critical Step)**
-   **Action:** The model's behavior is controlled by `.yaml` configuration files in the `experiment/` directory. You must copy and modify one of these.
    1.  Find the appropriate config file (e.g., `experiment/gen4/base.yaml`).
    2.  **Change the number of classes.** The original model was trained on 7 classes. You need to change this to `num_classes: 1` (or more, if you have multiple drone types). This is the most important change.
    3.  **Adjust the learning rate.** For fine-tuning, you should start with a much smaller learning rate than the original training. A good starting point is `1e-5`.

**2.3. Run the Fine-Tuning Script**
-   **Action:** Use the `RVT/train.py` script, but with crucial changes:
    -   Point `dataset.path` to your new preprocessed drone dataset directory.
    -   Load a **pre-trained checkpoint** from the original automotive dataset using the `checkpoint=` argument. This initializes your model with powerful, pre-existing knowledge.
    -   Ensure the script is using your new, modified configuration file.

### Phase 3: Evaluation and Inference

**3.1. Evaluate Performance**
-   **Action:** Once your model has been fine-tuned, use the `RVT/validation.py` script on your `test` set to calculate the mean Average Precision (mAP) and verify its accuracy on the new 'drone' class.

**3.2. Prepare the Demo**
-   **Action:** Create a simple Python script that loads your fine-tuned model checkpoint, consumes a new event stream, and overlays the predicted bounding boxes for your final presentation.

## 4. Recommended Tools

-   **Annotation:** [CVAT](https://github.com/cvat-ai/cvat)
-   **Environment:** Nix (using the provided `flake.nix`)
-   **Training & Evaluation:** The existing `ssms_event_cameras` repository.
-   **Experiment Tracking:** [Weights & Biases (wandb)](https://wandb.ai/) (already integrated into the training script).
