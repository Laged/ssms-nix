# Documentation Index

This directory contains all documentation for the **SSMs Event Cameras** project, organized into logical categories for easy navigation.

## Quick Start

1. **New to the project?** Start with [00_hackathon_plan.md](00_hackathon_plan.md)
2. **Setting up the environment?** See [06_setup_notes.md](06_setup_notes.md)
3. **Having issues?** Check [08_fix_instructions.md](08_fix_instructions.md)
4. **Platform compatibility?** See [07_platform_support.md](07_platform_support.md)

---

## Documentation Structure

### 🎯 Project Overview & Strategy

These documents explain the hackathon challenge, our approach, and the strategic decisions behind our implementation.

| File | Description |
|------|-------------|
| [00_hackathon_plan.md](00_hackathon_plan.md) | **Main hackathon plan** - The complete execution strategy, lore, and phased approach for the Sensofusion challenge |
| [01_event_based_drones_summary.md](01_event_based_drones_summary.md) | **Strategy summary** - Overview of approaches for event-based drone detection (deblur & detect vs. end-to-end fusion) |
| [02_ssms_for_drones.md](02_ssms_for_drones.md) | **S5-ViT adaptation plan** - Concrete plan for fine-tuning S5-ViT to detect drones via transfer learning |
| [03_dataset_for_drones.md](03_dataset_for_drones.md) | **Dataset strategy** - Analysis of relevant datasets (Prophesee GEN1/GEN4, DAVIS) and workflow for custom drone data |

### 🔧 Technical Reference

Technical documentation about the S5-ViT model, setup, and platform support.

| File | Description |
|------|-------------|
| [04_ssms_event_cameras_reference.md](04_ssms_event_cameras_reference.md) | **S5-ViT technical guide** - Detailed reference for the State Space Models for Event Cameras framework |
| [05_state_space_models_paper.pdf](05_state_space_models_paper.pdf) | **Research paper** - Original CVPR 2024 paper on S5-ViT (arXiv:2402.15584) |
| [06_setup_notes.md](06_setup_notes.md) | **Setup guide** - First-time installation, requirements, verification steps, and troubleshooting |
| [07_platform_support.md](07_platform_support.md) | **Platform compatibility** - Detailed comparison of Linux, macOS, and GPU support (CUDA vs. MPS) |
| [08_fix_instructions.md](08_fix_instructions.md) | **Troubleshooting** - Solutions for common build errors and configuration issues |

---

## Document Categories Explained

### Project Strategy Documents (00-03)

These documents form the **intellectual foundation** of the project:

- **Why event cameras?** They don't suffer from motion blur at high speeds
- **Why S5-ViT?** State-of-the-art model specifically designed for event camera object detection
- **Why transfer learning?** Leverage pre-trained automotive models and adapt to drones
- **What data do we need?** Custom annotated drone footage + preprocessing pipeline

Read these to understand **what we're building and why**.

### Technical Reference Documents (04-08)

These documents are for **implementation and troubleshooting**:

- **How to set up the environment?** Using Nix flakes for reproducibility
- **What platforms are supported?** Linux (CUDA) fully supported, macOS (MPS) for development only
- **How to run training/evaluation?** Commands, batch sizes, GPU requirements
- **Common issues?** Build errors, download buffer, platform-specific problems

Refer to these when **actually running the code**.

---

## Reading Path by Use Case

### 🚀 "I want to understand the project"
1. [00_hackathon_plan.md](00_hackathon_plan.md) - Overall vision
2. [01_event_based_drones_summary.md](01_event_based_drones_summary.md) - Technical approach
3. [02_ssms_for_drones.md](02_ssms_for_drones.md) - Implementation details

### 💻 "I want to run the code"
1. [06_setup_notes.md](06_setup_notes.md) - Setup instructions
2. [07_platform_support.md](07_platform_support.md) - Check your platform
3. [08_fix_instructions.md](08_fix_instructions.md) - If you encounter issues

### 📚 "I want to understand the model"
1. [04_ssms_event_cameras_reference.md](04_ssms_event_cameras_reference.md) - S5-ViT overview
2. [05_state_space_models_paper.pdf](05_state_space_models_paper.pdf) - Academic paper

### 📊 "I want to prepare data"
1. [03_dataset_for_drones.md](03_dataset_for_drones.md) - Dataset strategy
2. [04_ssms_event_cameras_reference.md](04_ssms_event_cameras_reference.md) - Data format details

---

## File Naming Convention

Files are numbered to indicate their recommended reading order:

- **00-03**: Project overview and strategy (read first)
- **04-05**: Core technical reference (for deep dives)
- **06-08**: Setup and troubleshooting (practical implementation)

---

## External Resources

### Official Links
- **S5-ViT Repository**: https://github.com/uzh-rpg/ssms_event_cameras
- **Paper**: [State Space Models for Event Cameras](https://arxiv.org/abs/2402.15584)
- **CVPR 2024 Poster**: [Download](https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/Zubic_CVPR24_poster.pdf)
- **Video**: [YouTube Presentation](https://www.youtube.com/watch?v=WRZZJn6Me9M)

### Related Projects
- **RVT**: https://github.com/uzh-rpg/RVT (predecessor to S5-ViT)
- **CVAT**: https://github.com/cvat-ai/cvat (annotation tool)

### Datasets
- **Prophesee GEN1**: [Download](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar)
- **Prophesee GEN4**: [Download](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar)
- **DAVIS**: https://rpg.ifi.uzh.ch/davis_data.html

---

## Contributing to Documentation

When adding new documentation:

1. **Choose appropriate number**: Add to the end of the relevant category
2. **Use descriptive names**: `NN_category_description.md`
3. **Update this index**: Add entry to the relevant table
4. **Update README.md**: Link to the document if it's important for setup

---

## Document Maintenance

### Last Updated
- **Index created**: 2025-11-14
- **Project status**: Hackathon preparation phase
- **Documentation complete**: ✅ Yes

### Version Notes
- v1.0 (2025-11-14): Initial structured documentation with numbered files
- Replaced old `plan.md` with comprehensive `00_hackathon_plan.md`
- Moved all technical docs from root to `docs/`
- Created clear categorization and reading paths
