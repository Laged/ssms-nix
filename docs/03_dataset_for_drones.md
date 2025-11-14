# Datasets for Drone Detection: A Strategic Guide

This document analyzes the most relevant public event-camera datasets and provides a strategic workflow for using them to achieve the hackathon's goal: fine-tuning the S5-ViT model to detect drones.

## 1. The Core Data Challenge

The S5-ViT model, as documented in `ssms_event_cameras.md`, does not accept raw event data (e.g., `.bag`, `.raw` files). It requires a very specific **pre-processed HDF5 (`.h5`) format** that combines event streams and bounding box annotations.

Since no public "drone" dataset exists in this format, your primary task is **data engineering**. You must create a new drone dataset and convert it into this required HDF5 format. The public datasets are essential tools to help you succeed in this task.

## 2. Analysis of Key Public Datasets

Think of these datasets not as final solutions, but as tools for verification, development, and transfer learning.

| Dataset | Resolution | Labels | Raw Format | Role in Your Hackathon |
| :--- | :--- | :--- | :--- | :--- |
| **Prophesee GEN4 (1Mpx)** | ~1280x720 | **Yes** (Cars, Peds, etc.) | `.dat` | **Transfer Learning Source** |
| **DSEC** | 640x480 | **Yes** (Cars, Peds, etc.) | ROS Bag (`.bag`) | Rich Research / Future Work |
| **DAVIS `shapes_6dof`** | 346x260 | **No** | ROS Bag (`.bag`) | **Preprocessing Development** |

---

### **1. Prophesee GEN4 (1Mpx) Automotive Dataset**

-   **Characteristics:** This is the most important public dataset for your project. It's a large-scale, high-resolution (~1MP) collection of driving scenes with millions of high-quality bounding box labels for cars, pedestrians, cyclists, and more.
-   **Compatibility with S5-ViT:** **Perfect.** The S5-ViT model was designed for and trained on this dataset. The official pre-trained checkpoints are directly compatible with the pre-processed HDF5 version of this data.
-   **Your Goal (Drone Detection):**
    -   **Role:** **Transfer Learning Source.** The knowledge the S5-ViT model has learned from this dataset (how to recognize shapes, track motion, etc.) is the foundation you will build upon. You will load its pre-trained weights before you start fine-tuning on your drone data.
    -   **Resolution Match:** Its ~1MP resolution is an excellent match for your project's 1280x720 UE-39B0XCP-E camera, making the learned features more directly transferable.

### **2. DAVIS `shapes_6dof` Dataset**

-   **Characteristics:** A simple dataset featuring high-contrast geometric shapes undergoing fast motion. It is provided as standard ROS Bag (`.bag`) files, a common format for raw sensor data. It has no object detection labels.
-   **Compatibility with S5-ViT:** Not directly usable for training (no labels), but its raw format is key.
-   **Your Goal (Drone Detection):**
    -   **Role:** **Preprocessing Development & Debugging.** Before you tackle your large, custom drone dataset, you need to perfect the script that converts raw data into the HDF5 format. The `shapes_6dof` dataset is the perfect "toy" problem for this:
        1.  It's small and easy to manage.
        2.  It uses a standard `.bag` format, which is a good proxy for other raw data formats.
        3.  You can focus solely on getting the data conversion right without worrying about complex annotations.

### **3. DSEC (Driving Scenario Dataset)**

-   **Characteristics:** An extremely rich research dataset with synchronized stereo event cameras, stereo RGB cameras, and LiDAR. It also has bounding box labels.
-   **Compatibility with S5-ViT:** The data format and labels would need to be converted via the preprocessing pipeline, just like your custom dataset.
-   **Your Goal (Drone Detection):**
    -   **Role:** **Future Work / Ambitious Extension.** The multi-modal nature of this dataset (especially stereo events) is powerful but adds significant complexity. For a time-constrained hackathon, it is not the recommended starting point. However, if you were to extend the project, the stereo data could enable 3D drone tracking.

## 3. The Recommended Dataset Workflow for the Hackathon

Follow these steps in order to mitigate risk and ensure you have a working pipeline.

**Step 1: Verify Your Environment with Prophesee GEN4**
-   **Action:** Before writing any code, download the **pre-processed** GEN4 dataset and an official S5-ViT checkpoint.
-   **Goal:** Run the `validation.py` script and successfully reproduce the mAP score reported in the paper.
-   **Outcome:** This confirms your entire software and hardware environment is set up correctly.

**Step 2: Develop Your Preprocessing Script with a DAVIS Dataset**
-   **Action:** Take the `shapes_6dof` dataset (a `.bag` file). Adapt the preprocessing scripts from the `RVT` codebase to read this `.bag` file and convert its event data into the required `.h5` format.
-   **Goal:** Create a working conversion script for a standard, raw data format.
-   **Outcome:** You now have a tested and debugged data pipeline, ready to be adapted for your final dataset.

**Step 3: Process Your Custom Drone Dataset**
-   **Action:** Now, modify the script from Step 2 to work with your final dataset. This involves:
    1.  Changing the input reader to handle the raw data from your UE-39B0XCP-E camera.
    2.  Adding the logic to parse the COCO-format JSON file containing your drone bounding box annotations.
-   **Goal:** Generate the final `train`, `val`, and `test` directories containing the HDF5 files for your drone dataset.
-   **Outcome:** You are now ready to begin fine-tuning the S5-ViT model as described in `ssms_for_drones.md`.
