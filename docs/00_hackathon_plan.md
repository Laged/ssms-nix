# 10KxUFOs: A State-of-the-Art Approach to Event-Based Drone Detection

This document outlines the official plan for the Sensofusion hackathon. It supersedes the original `plan.md` by incorporating deep research into a concrete, actionable strategy for detecting high-speed drones using event cameras.

### Our Journey So Far

Our initial approach considered using standard computer vision models like YOLO on RGB camera data. However, research quickly revealed this would fail due to the extreme motion blur caused by high-speed targets. This led us to pivot to a more robust, event-camera-native strategy. We have researched state-of-the-art models, analyzed the best way to adapt them to our specific problem, and formulated a detailed data-centric workflow. This plan reflects that refined strategy.

---

## Lore

In the year 2030 a sudden event changed humanity. Drones - owned by either nations, corporations, or individuals - had long been common and airspace defense had been developed around RF-data-based detection. However, without explanation, huge spaceships appeared around earth, dropping thousands of scouting drones powered by Alien technology.

Suddenly Finland was overwhelmed by over 10 000 unique-looking Unidentified Flying Objects hovering their airspace on a daily basis. Identifying and monitoring the latest threat, the Droplets, was crucial for national security.

Named Droplets based on their looks, their RF data seemed to spoof human drones, even though visually the drones looked clearly different. The good thing about Droplets was that by monitoring their RF-data and visually inspecting their locations with high-framerate footage from Event Based cameras it became obvious whether the flying objects were human or not.

## The Sensofusion challenge

Sensofusion is inviting you to explore unique and unusual camera systems to solve real-world problems.

Event Cameras are highly unusual cameras. They have very high dynamic range, almost no latency, minimal motion blur, and high temporal resolution. Can you figure out how to use such a camera to detect objects that move extremely fast?

## Our Approach: Transfer Learning with State Space Models

Our approach is to treat this as a **transfer learning** problem. Instead of building a simple detector from scratch, we will adapt a state-of-the-art, pre-trained event-based object detection model to our specific domain of drone detection.

The core model we will use is **S5-ViT**, a powerful architecture that uses a Vision Transformer (ViT) combined with State Space Models to effectively process the asynchronous, sequential nature of event data.

Our strategy is to take the S5-ViT model, which is pre-trained on large-scale automotive datasets, and **fine-tune** it on a new, custom-annotated dataset of drone footage captured with our project's event camera. This allows us to leverage the immense knowledge already embedded in the pre-trained model and apply it to our novel problem.

For a full breakdown of this strategy, see **`ssms_for_drones.md`**.

## Technologies & Datasets

Our technology stack is centered around state-of-the-art, open-source tools to ensure a reproducible and efficient workflow.

#### **Primary Model: S5-ViT (State Space Models for Event Cameras)**
-   **Description:** A cutting-edge object detection model designed specifically for event cameras. It is the core of our detection pipeline.
-   **GitHub:** [https://github.com/uzh-rpg/ssms_event_cameras](https://github.com/uzh-rpg/ssms_event_cameras)
-   **Detailed Docs:** See **`ssms_event_cameras.md`** for a full breakdown and setup guide.

#### **Development Environment: Nix with Flakes**
-   **Description:** To avoid setup issues and ensure a perfectly reproducible environment, we will use the Nix package manager with the provided `flake.nix` file. This will automatically install all required Python packages, CUDA libraries, and other dependencies.

#### **Annotation Tool: CVAT (Computer Vision Annotation Tool)**
-   **Description:** A powerful, open-source tool for creating the bounding box annotations for our custom drone dataset.
-   **GitHub:** [https://github.com/cvat-ai/cvat](https://github.com/cvat-ai/cvat)

#### **Key Datasets**
-   **Description:** Our strategy relies on using multiple datasets for different purposes. A full analysis is available in **`dataset_for_drones.md`**.
    -   **Transfer Learning Source:** **Prophesee GEN4 (1Mpx) Dataset**. We will use the weights from the S5-ViT model trained on this dataset as the starting point for our fine-tuning.
    -   **Preprocessing Development:** **DAVIS `shapes_6dof` Dataset**. A small, simple dataset we will use to debug our data conversion pipeline before processing our final drone data.
    -   **Final Target:** **Custom Drone Dataset**. The dataset captured with the **IDS UE-39B0XCP-E** camera, which we will annotate and use to fine-tune the model.

## Hackathon Execution Plan

We will follow a phased approach to mitigate risk and ensure steady progress.

### Phase 1: Data Acquisition & Preparation (The #1 Priority)
*This is the most critical and time-consuming phase.*
1.  **Data Collection:** Acquire the raw event stream from the UE-39B0XCP-E camera.
2.  **Annotation:** Use **CVAT** to draw bounding boxes on all drones in the dataset. Export these labels in COCO format.
3.  **Preprocessing:** Adapt the scripts from the `ssms_event_cameras` repository to convert our raw data and COCO annotations into the required **HDF5 (`.h5`) format**. We will debug this script using the DAVIS `shapes_6dof` dataset first.
4.  **Dataset Splits:** Divide the final HDF5 files into `train`, `val`, and `test` sets.

### Phase 2: Model Fine-Tuning
1.  **Environment Setup:** Run `nix develop` in the `ssms_event_cameras` project to activate the pre-configured environment.
2.  **Verify Setup:** Before using our data, run the pre-trained S5-ViT model on the pre-processed Prophesee GEN4 dataset to confirm the baseline performance and ensure the environment is correct.
3.  **Configure for Fine-Tuning:** Modify the model's `.yaml` configuration file to change the number of output classes to `1` (for "drone") and set a low learning rate suitable for fine-tuning (e.g., `1e-5`).
4.  **Run Training:** Execute the `train.py` script, pointing it to our new drone dataset and loading the pre-trained automotive checkpoint. Monitor progress using Weights & Biases.

### Phase 3: Evaluation & Demo
1.  **Evaluate:** Run the `validation.py` script on our `test` set to calculate the final accuracy (mAP) of our fine-tuned drone detector.
2.  **Demo:** Create a simple inference script to run our final model on a live or recorded event stream, visualizing the predicted bounding boxes in real-time.

## Demo

The final demo will showcase the fine-tuned S5-ViT model performing real-time object detection on a novel event-camera stream featuring drones. We will visualize the model's output by drawing bounding boxes with the 'drone' class label and a confidence score over the video feed.

## Key Learnings

-   The challenges and importance of a robust data engineering pipeline for event cameras.
-   The power of transfer learning to adapt state-of-the-art models to new, niche domains.
-   How to create and use reproducible machine learning environments with Nix.
-   The practical differences between automotive and aerial object detection.

## What Next

-   **Multi-modal Fusion:** Integrate the RGB stream from the camera to potentially improve accuracy further.
-   **3D Tracking:** Explore using stereo event data (from a dataset like DSEC) to enable 3D position and velocity tracking of detected drones.
-   **On-device Optimization:** Investigate model quantization and optimization for deployment on embedded hardware.

---

## Stretch Goals

These are advanced tasks that can be pursued if the core objectives are met and time permits. They represent opportunities to push the boundaries of the project and showcase additional capabilities.

### 1. Live Hardware Demo

-   **Goal:** Adapt the fine-tuned S5-ViT model to process a live event camera feed from the onsite hardware.
-   **Context:** While the primary challenge uses pre-recorded data, the ability to connect to a live camera feed at the booth is an extra part of the challenge.
-   **Action:** This will involve developing a real-time data ingestion pipeline that can read events directly from the camera interface (e.g., USB 3.0 for the UE-39B0XCP-E), convert them into the model's input format on-the-fly, and display detections with minimal latency.

### 2. Multi-Sensor Use Case Demo with Map Simulation

-   **Goal:** Create a visual demonstration of a wider-area drone detection system combining RF and camera data.
-   **Concept:** Simulate a scenario where initial, coarse drone locations are provided by RF data (covering a large area). These locations then cue static event cameras to focus and provide precise visual classification.
-   **Action:** Develop a simple map-based visualization.
    -   **RF Simulation:** Display simulated RF detections as approximate drone locations on the map.
    -   **Camera Cueing:** Show how these RF detections "point" a simulated static event camera.
    -   **Camera-Based Classification:** When a drone enters the simulated camera's field of view, display the S5-ViT model's classification (e.g., "Droplet detected") and bounding box.

### 3. Simulator-Based Visualization

-   **Goal:** Showcase our approach within a relevant simulation environment.
-   **Context:** This could be a ROS simulator, an event camera simulator (like ESIM), or even a custom Rust/Bevy simulator.
-   **Action:** Integrate the fine-tuned S5-ViT model into a chosen simulator.
    -   **ESIM Integration:** If using ESIM, generate simulated drone footage and run our model within the simulator's framework, visualizing detections.
    -   **Custom Simulator:** If building a custom simulator (e.g., with Rust/Bevy), focus on rendering drone models and their event-camera signatures, then overlaying our model's detections. This would allow for highly controlled and customizable demonstration scenarios.
