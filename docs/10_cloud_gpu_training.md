# Cloud GPU Training Guide for S5-ViT

This guide provides a comprehensive analysis of cloud GPU options for training the S5-ViT model, including setup instructions for deploying this Nix-based environment on various cloud platforms.

## Training Requirements

Based on the [official S5-ViT repository](https://github.com/uzh-rpg/ssms_event_cameras), the hardware requirements are:

### Gen4 (1 Mpx) Dataset
- **GPUs Required:** **2x NVIDIA A100 80GB**
- **Batch Size:** 6 per GPU (effective batch size: 12)
- **Workers:** 12 per GPU for training, 4 per GPU for evaluation
- **VRAM Usage:** ~70-75GB per GPU during training
- **Training Time:** ~24-48 hours for full training run

### Gen1 Dataset
- **GPUs Required:** **1x NVIDIA A100 80GB**
- **Batch Size:** 8 per GPU
- **Workers:** 24 for training, 8 for evaluation
- **VRAM Usage:** ~75GB during training
- **Training Time:** ~18-36 hours for full training run

### Why A100 80GB?
- **VRAM Requirements:** The model + data + gradients require substantial memory
- **Performance:** A100 Tensor Cores optimized for mixed-precision training
- **Batch Size:** Larger batch sizes improve model convergence
- **State Space Models:** S5 layers benefit from high memory bandwidth

**Important:** The original repository specifically mentions 2x A100 80GB GPUs for Gen4 training. Using smaller GPUs (like A100 40GB, V100, or RTX 3090) will require:
- Reduced batch sizes (slower training, potentially worse convergence)
- Gradient accumulation (slower training)
- Potential model modifications

---

## Accelerated Training: 8x A100 (12-16 Hours Instead of 48)

### Can We Train Faster?

**Yes!** By scaling to **8x A100 80GB**, you can reduce Gen4 training from **48 hours to ~14-16 hours** (~3x speedup).

#### Scaling Analysis

**Current Setup (2x A100):**
- Batch size per GPU: 6
- Effective batch size: 12
- Training time: 48 hours
- **Total: 96 GPU-hours**

**8x A100 Setup:**
- Batch size per GPU: 6 (unchanged)
- Effective batch size: 48 (4x larger)
- Theoretical time: 12 hours (perfect 4x scaling)
- **Realistic time: 14-16 hours** (75-85% scaling efficiency)

**Why not perfect 12 hours?**
- Communication overhead between 8 GPUs
- Gradient synchronization latency
- Larger batch size (48 vs 12) convergence effects
- PyTorch Lightning DDP overhead (~15-25% at 8 GPUs)

#### Learning Rate Scaling

The official repo specifies: `lr = 2e-4 * sqrt(effective_batch_size/8)`

**With 2x A100 (batch=12):**
```
lr = 2e-4 × sqrt(12/8) = 2.45e-4
```

**With 8x A100 (batch=48):**
```
lr = 2e-4 × sqrt(48/8) = 2e-4 × sqrt(6) = 4.9e-4 (~2x higher)
```

This learning rate increase is necessary for convergence with larger batch sizes.

#### Configuration for 8x A100

Our `flake.nix` already supports 8 GPUs! Just specify the GPU IDs:

```bash
# In nix develop shell:
DATA_DIR=./data/gen4 \
GPU_IDS="[0,1,2,3,4,5,6,7]" \
BATCH_SIZE_PER_GPU=6 \
WANDB_GROUP=8gpu_fast \
s5-train
```

PyTorch Lightning will automatically:
- Distribute data across all 8 GPUs
- Synchronize gradients using DDP (DistributedDataParallel)
- Handle multi-GPU communication
- Save checkpoints from rank 0

#### Cloud Providers with 8x A100 80GB

| Provider | Hourly Rate | 15h Training Cost | Availability | Notes |
|----------|-------------|-------------------|--------------|-------|
| **RunPod Community** | $9.52/hr | **$142.80** | Good | Best value for 8-GPU |
| **RunPod Secure** | $15.12/hr | $226.80 | Excellent | Enterprise reliability |
| AWS p4d.24xlarge | ❌ $24.15/hr | ❌ N/A | Good | **Only 40GB A100s!** Won't work |
| AWS p5.48xlarge | $98.32/hr | $1,474.80 | Excellent | 8x H100 - overkill & expensive |
| Lambda Labs | Unknown | N/A | Poor | Frequent capacity issues |
| Vast.ai | ~$12-16/hr | $180-240 | Variable | Marketplace - risky |

**Recommendation: RunPod Community Cloud** - $143 for 15 hours of 8x A100 training.

⚠️ **AWS Warning:** p4d.24xlarge has 8x A100 **40GB** (not 80GB). This won't work for our training (requires 70-75GB per GPU).

#### Cost Comparison: 2x vs 8x A100

| Configuration | Provider | Total Cost | Training Time | Cost/Hour | Speed Multiplier |
|--------------|----------|------------|---------------|-----------|------------------|
| 2x A100 (baseline) | Hyperstack | **$91.20** | 48 hours | $1.90/hr | 1x |
| 2x A100 | TensorDock Spot | $64.32 | 48 hours | $1.34/hr | 1x |
| **8x A100** | **RunPod Community** | **$142.80** | **15 hours** | $9.52/hr | **3.2x faster** ⚡ |
| 8x A100 | RunPod Secure | $226.80 | 15 hours | $15.12/hr | 3.2x faster |

**Analysis:**
- 8x A100 costs **56% more** than cheapest 2x option ($143 vs $91)
- But delivers training **3.2x faster** (15h vs 48h)
- **Cost per GPU-hour is similar:** ~$9.50/hr ÷ 8 = $1.19/GPU vs $1.90 ÷ 2 = $0.95/GPU

#### When to Use 8x A100

**✅ Use 8x A100 When:**
1. **Time-critical** - Conference deadline, demo day, hackathon
2. **Iterative development** - Need to run 3-5 training experiments quickly
3. **Hyperparameter tuning** - Multiple runs in rapid succession
4. **Same-day results** - Need trained model within 24 hours
5. **Cost of time > cost of compute** - Your time is valuable

**❌ Stick with 2x A100 When:**
1. **Budget constrained** - 50-150% cost increase matters
2. **Single training run** - Not doing multiple experiments
3. **No deadline pressure** - Can wait 2-3 days
4. **Uncertain about setup** - Want to validate pipeline first

#### Recommended Strategy: Hybrid Approach

**Phase 1: Validate with 2x A100** (~$90, 48 hours)
- Confirm data pipeline works correctly
- Validate training converges
- Check checkpoint saving
- Test W&B logging
- **Investment:** $90, 2 days

**Phase 2: Iterate with 8x A100** (~$143 per run, 15 hours)
- Hyperparameter optimization
- Model architecture ablations
- Learning rate experiments
- Final production models
- **Investment:** $143 × 3 runs = $429, 2 days total

**Total: $520 for comprehensive research in 4 days**

vs.

**All on 2x A100:** $360 for 4 runs, but takes **8 days**

**Time savings: 4 days (50% faster overall)** for 44% more cost

#### Setup Guide: 8x A100 on RunPod

```bash
# 1. Create Pod via RunPod Console
#    - GPU Type: A100 80GB
#    - GPU Count: 8
#    - Storage: 500GB persistent volume
#    - Container Disk: 100GB

# 2. SSH into pod
ssh root@<POD_IP> -p <SSH_PORT>

# 3. Install Nix
sh <(curl -L https://nixos.org/nix/install) --daemon
exec bash
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf

# 4. Setup project
git clone https://github.com/Laged/ssms-nix.git
cd ssms-nix
git clone https://github.com/uzh-rpg/ssms_event_cameras.git

# 5. Download data to persistent storage
mkdir -p /workspace/data
cd /workspace/data
curl -L -O https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar
tar -xf gen4.tar && rm gen4.tar

# 6. Start training with 8 GPUs
cd ~/ssms-nix
nix develop

# Set W&B credentials
export WANDB_API_KEY="your_key_here"

# Launch 8-GPU training
DATA_DIR=/workspace/data/gen4 \
GPU_IDS="[0,1,2,3,4,5,6,7]" \
BATCH_SIZE_PER_GPU=6 \
WANDB_GROUP=8gpu_training \
s5-train

# Monitor GPUs (in another SSH session)
watch -n 1 nvidia-smi
```

#### Monitoring 8-GPU Training

```bash
# Check GPU utilization
nvidia-smi dmon -s ucm

# Should show all 8 GPUs at ~90-100% utilization
# Example output:
# gpu   pwr  gtemp  mtemp     sm    mem    enc    dec   ...
#   0    300     65     65    100     85      0      0   ...
#   1    300     66     66    100     86      0      0   ...
#   2    298     65     65     99     85      0      0   ...
#   3    301     67     67    100     87      0      0   ...
#   4    299     65     66    100     85      0      0   ...
#   5    300     66     65     99     86      0      0   ...
#   6    302     67     67    100     87      0      0   ...
#   7    300     65     65    100     85      0      0   ...

# Check training throughput
# Should see ~3-4x samples/sec compared to 2-GPU setup

# Monitor loss curves via W&B
# https://wandb.ai
```

#### Scaling Efficiency Tips

**Maximize 8-GPU Performance:**

1. **Network Bandwidth:** Ensure high-bandwidth interconnect
   - RunPod Secure Cloud has optimized networking
   - Community Cloud varies by host

2. **Data Loading:** Increase worker processes
   ```bash
   # Our defaults are optimized for 2 GPUs
   # For 8 GPUs, consider increasing:
   TRAIN_WORKERS=48  # 12 per GPU × 4
   EVAL_WORKERS=16   # 4 per GPU × 4
   ```

3. **Gradient Accumulation:** Not needed with 8 GPUs
   - Effective batch size of 48 is already large
   - Sufficient for good convergence

4. **Mixed Precision:** Already enabled in our setup
   - FP16/BF16 reduces communication overhead
   - Faster gradient synchronization

5. **Monitoring:** Use `torch.distributed.barrier()` sparingly
   - Our code already optimized
   - Avoid unnecessary synchronization points

#### Expected Results

**Training Metrics (8x A100, 15 hours):**
- Time per epoch: ~20-25 minutes (vs 80-100 min on 2x A100)
- Total epochs: ~30-40 epochs in 15 hours
- Final mAP: Should match 2x A100 results (~47.7-47.8 mAP)
- Convergence: May be slightly different curve shape due to larger batch size

**If results differ significantly from 2x A100:**
- Check learning rate scaling (should be 4.9e-4)
- Verify effective batch size (should be 48)
- Monitor for gradient explosion (rare with proper LR)
- Consider warmup steps for large batch training

---

## Top 5 Cloud GPU Providers (2025)

Based on comprehensive market research in early 2025, here are the top 5 providers ranked by cost-effectiveness and reliability for A100 80GB training:

### 1. 🏆 Hyperstack (Best Value)

**Pricing:** $0.95/hr per A100 80GB (lowest confirmed pricing)

**Pros:**
- ✅ **Cheapest confirmed pricing** - No hidden fees
- ✅ **Stable infrastructure** - Enterprise-grade reliability
- ✅ **Full root access** - Complete control over environment
- ✅ **Fast provisioning** - Usually instant availability
- ✅ **Standard Ubuntu base** - Easy Nix installation

**Cons:**
- ❌ Smaller company - Less established than major cloud providers
- ❌ Limited documentation compared to AWS/GCP
- ❌ No managed ML services (but we're using our own Nix setup)

**Best For:** Budget-conscious training with reliable uptime

**Cost Estimate:**
- Gen4 (2x A100, 48 hours): 2 × $0.95 × 48 = **$91.20**
- Gen1 (1x A100, 36 hours): 1 × $0.95 × 36 = **$34.20**

---

### 2. TensorDock (Best for Spot Instances)

**Pricing:**
- Regular: $1.42/hr per A100 80GB
- Spot: $0.67/hr per A100 80GB

**Pros:**
- ✅ **Ultra-cheap spot instances** - 50% cheaper than regular pricing
- ✅ **Good availability** - Usually A100s in stock
- ✅ **Flexible configurations** - Custom CPU/RAM/storage
- ✅ **SSH access** - Full control

**Cons:**
- ❌ **Spot instances can be interrupted** - Must handle checkpointing
- ❌ Less polished interface compared to competitors
- ❌ Documentation could be better

**Best For:** Interruptible workloads with good checkpointing (which our PyTorch Lightning setup has)

**Cost Estimate (Spot):**
- Gen4 (2x A100, 48 hours): 2 × $0.67 × 48 = **$64.32** 💰
- Gen1 (1x A100, 36 hours): 1 × $0.67 × 36 = **$24.12** 💰

**Cost Estimate (Regular):**
- Gen4 (2x A100, 48 hours): 2 × $1.42 × 48 = **$136.32**
- Gen1 (1x A100, 36 hours): 1 × $1.42 × 36 = **$51.12**

---

### 3. RunPod (Best Reliability)

**Pricing:**
- Community Cloud: ~$1.19/hr per A100 80GB
- Secure Cloud: ~$1.89/hr per A100 80GB
- Serverless: $2.17-2.72/hr (not recommended for multi-day training)

**Pros:**
- ✅ **Excellent reliability** - Industry-leading uptime
- ✅ **Great documentation** - Well-documented API and CLI
- ✅ **Community support** - Active Discord community
- ✅ **Persistent storage** - Easy data management
- ✅ **SSH + Jupyter** - Multiple access methods

**Cons:**
- ❌ Community Cloud can have variable availability
- ❌ Slightly more expensive than Hyperstack/TensorDock
- ❌ Secure Cloud significantly pricier

**Best For:** Production training runs where reliability > cost

**Cost Estimate (Community Cloud):**
- Gen4 (2x A100, 48 hours): 2 × $1.19 × 48 = **$114.24**
- Gen1 (1x A100, 36 hours): 1 × $1.19 × 36 = **$42.84**

---

### 4. Lambda Labs (Best Developer Experience)

**Pricing:** $1.10/hr per A100 (SXM4 variant)

**Pros:**
- ✅ **Optimized for ML** - Lambda Stack pre-installed (CUDA, cuDNN, etc.)
- ✅ **Simple interface** - Clean, focused on ML workloads
- ✅ **Good performance** - High-quality hardware
- ✅ **Excellent documentation** - ML-focused guides
- ✅ **Active community** - Popular in ML research

**Cons:**
- ❌ **Frequent capacity shortages** - A100s often sold out
- ❌ **Unpredictable availability** - Can't rely on instant provisioning
- ❌ Limited to pre-configured instance types
- ❌ No spot/preemptible instances

**Best For:** Quick experiments when capacity is available (not reliable for planned training runs)

**Cost Estimate:**
- Gen4 (2x A100, 48 hours): 2 × $1.10 × 48 = **$105.60**
- Gen1 (1x A100, 36 hours): 1 × $1.10 × 36 = **$39.60**

**⚠️ Warning:** Availability issues make Lambda Labs unreliable for time-sensitive projects.

---

### 5. Vast.ai (Most Flexible)

**Pricing:** ~$1.57/hr per A100 80GB (marketplace pricing, varies)

**Pros:**
- ✅ **Competitive marketplace** - Can find cheap deals
- ✅ **GPU diversity** - Wide range of hardware options
- ✅ **Flexible pricing** - Negotiate with hosts
- ✅ **Low barrier to entry** - Easy signup
- ✅ **Interruptible instances** - Even cheaper spot-like pricing

**Cons:**
- ❌ **Unreliable hosts** - Nodes can disappear mid-training
- ❌ **Variable performance** - Quality depends on host
- ❌ **Complex interface** - Marketplace model can be confusing
- ❌ **No SLA guarantees** - No recourse if instance goes down

**Best For:** Experimentation and short runs, not critical production training

**Cost Estimate:**
- Gen4 (2x A100, 48 hours): 2 × $1.57 × 48 = **$150.72**
- Gen1 (1x A100, 36 hours): 1 × $1.57 × 36 = **$56.52**

**⚠️ Warning:** High risk of interruption. Only use if budget is extremely tight and you have robust checkpointing.

---

## Cost Comparison Summary

| Provider | Gen4 (2x A100, 48h) | Gen1 (1x A100, 36h) | Reliability | Recommendation |
|----------|--------------------:|--------------------:|-------------|----------------|
| **Hyperstack** | **$91.20** 🥇 | **$34.20** 🥇 | ⭐⭐⭐⭐ | **Best Value** |
| **TensorDock (Spot)** | **$64.32** 🏆 | **$24.12** 🏆 | ⭐⭐⭐ | **Cheapest** (if interruption OK) |
| TensorDock (Regular) | $136.32 | $51.12 | ⭐⭐⭐⭐ | Good |
| **RunPod (Community)** | $114.24 | $42.84 | ⭐⭐⭐⭐⭐ | **Most Reliable** |
| Lambda Labs | $105.60 | $39.60 | ⭐⭐⭐ | OK (if available) |
| Vast.ai | $150.72 | $56.52 | ⭐⭐ | Budget backup |

**Recommendation Tiers:**
1. **Best Overall:** Hyperstack ($91.20 for Gen4) - Great balance of cost and reliability
2. **Budget Champion:** TensorDock Spot ($64.32 for Gen4) - If you can handle interruptions
3. **Mission Critical:** RunPod Secure Cloud (~$181.44 for Gen4) - When you absolutely need uptime

---

## Deploying Nix on Cloud GPU Instances

All major cloud GPU providers offer Ubuntu-based instances with root access, making Nix installation straightforward. Here's how to deploy our flake on each platform:

### General Deployment Strategy

Our `flake.nix` is designed to be portable and reproducible. The deployment process is:

1. **SSH into instance** - All providers give you SSH access
2. **Install Nix** - Single-command installation
3. **Clone repository** - Get your code + flake
4. **Upload/mount data** - Transfer datasets (or mount cloud storage)
5. **Run training** - Use `nix run .#train`

The key advantage of Nix: **Same environment everywhere**. No conda, no Docker registry, no dependency hell.

---

## Platform-Specific Setup Guides

### 🏆 Setup Guide: Hyperstack

#### 1. Create Instance

```bash
# Via Hyperstack CLI or web console
# Select: A100 80GB x2, Ubuntu 22.04, 500GB storage
# Note your instance IP: <INSTANCE_IP>
```

#### 2. Connect and Install Nix

```bash
# SSH into instance
ssh ubuntu@<INSTANCE_IP>

# Install Nix (multi-user installation)
sh <(curl -L https://nixos.org/nix/install) --daemon

# Restart shell to load Nix
exec bash

# Enable flakes
mkdir -p ~/.config/nix
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf
```

#### 3. Setup Project

```bash
# Install git (if not pre-installed)
sudo apt-get update && sudo apt-get install -y git

# Clone your repository
git clone https://github.com/Laged/ssms-nix.git
cd ssms-nix

# Clone the upstream S5-ViT code
git clone https://github.com/uzh-rpg/ssms_event_cameras.git
```

#### 4. Upload Datasets

**Option A: Direct Upload (Small datasets)**
```bash
# From your local machine
scp -r /path/to/gen4.tar ubuntu@<INSTANCE_IP>:/home/ubuntu/ssms-nix/
ssh ubuntu@<INSTANCE_IP>
cd ssms-nix && tar -xf gen4.tar -C data/
```

**Option B: Cloud Storage (Recommended for large datasets)**
```bash
# On instance, download from cloud storage
cd ssms-nix
mkdir -p data
cd data

# Example: Download from direct URL
curl -L -O https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar
tar -xf gen4.tar && rm gen4.tar

# Or use s3cmd/rclone if data is in S3/GCS
```

#### 5. Start Training

```bash
cd /home/ubuntu/ssms-nix

# Enter Nix development shell (first time will take 10-20 minutes)
nix develop

# Download datasets and checkpoints (if needed)
s5-download-data

# Start training Gen4
DATA_DIR=./data/gen4 s5-train

# Monitor with W&B
# Training will log to Weights & Biases (configure WANDB_API_KEY)
```

#### 6. Monitor Training

```bash
# In another SSH session, monitor GPU usage
watch -n 1 nvidia-smi

# Check training logs
tail -f /home/ubuntu/ssms-nix/lightning_logs/version_*/events.out.tfevents.*

# Or monitor via W&B dashboard (recommended)
```

#### 7. Save Checkpoints

```bash
# Checkpoints are saved automatically in:
ls -lh lightning_logs/version_*/checkpoints/

# Copy best checkpoint to local machine
# On your local machine:
scp ubuntu@<INSTANCE_IP>:/home/ubuntu/ssms-nix/lightning_logs/version_0/checkpoints/best.ckpt ./
```

---

### Setup Guide: TensorDock

#### 1. Create Instance via Web Console

1. Go to https://tensordock.com
2. Select **A100 80GB** (Quantity: 1 or 2 depending on dataset)
3. Choose **Ubuntu 22.04**
4. Add SSH key
5. Choose **Spot** for cheapest ($0.67/hr) or **On-Demand** for reliability
6. Note: Spot instances can be interrupted - ensure checkpointing is enabled

#### 2. Install Nix and Setup

```bash
# Same as Hyperstack guide above
ssh user@<INSTANCE_IP>

# Install Nix
sh <(curl -L https://nixos.org/nix/install) --daemon
exec bash
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf

# Clone and setup
git clone https://github.com/Laged/ssms-nix.git
cd ssms-nix
git clone https://github.com/uzh-rpg/ssms_event_cameras.git
```

#### 3. Handle Spot Instance Interruptions

Our PyTorch Lightning setup automatically saves checkpoints, but on spot instances:

```bash
# Training will automatically resume from last checkpoint
# Start training with:
DATA_DIR=./data/gen4 s5-train

# If interrupted, simply re-run the same command
# Lightning will detect and resume from the latest checkpoint
```

**TensorDock Spot Best Practice:**
- Enable checkpoint saving every N steps (default in our config)
- Use W&B for logging (persists even if instance dies)
- Keep data on persistent storage (mount TensorDock volumes)

---

### Setup Guide: RunPod

RunPod offers multiple deployment options:

#### Option 1: Community Cloud (Cheapest)

```bash
# 1. Create Pod via RunPod web console
#    - Select: A100 80GB x2
#    - Template: Ubuntu + CUDA (or blank Ubuntu)
#    - Storage: 500GB persistent volume

# 2. Connect via SSH
runpodctl ssh <POD_ID>
# OR
ssh root@<POD_IP> -p <SSH_PORT>

# 3. Install Nix
sh <(curl -L https://nixos.org/nix/install) --daemon
exec bash
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf

# 4. Setup project (same as above)
git clone https://github.com/Laged/ssms-nix.git
cd ssms-nix
git clone https://github.com/uzh-rpg/ssms_event_cameras.git

# 5. Use RunPod persistent storage for datasets
# Data stored in /workspace persists across pod restarts
mkdir -p /workspace/data
cd /workspace/data
curl -L -O https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar
tar -xf gen4.tar

# 6. Start training
cd ~/ssms-nix
nix develop
DATA_DIR=/workspace/data/gen4 s5-train
```

#### Option 2: RunPod API/CLI Deployment

```bash
# Install RunPod CLI locally
pip install runpod

# Deploy pod via CLI
runpod create pod \
  --name s5-vit-training \
  --gpu-type "NVIDIA A100 80GB" \
  --gpu-count 2 \
  --container-disk-size 100 \
  --volume-size 500 \
  --ssh-key ~/.ssh/id_rsa.pub

# SSH and setup as above
```

**RunPod Advantages:**
- Persistent storage survives pod stops/starts
- Can pause pods to save money
- Excellent uptime for Community Cloud

---

### Setup Guide: Lambda Labs

#### 1. Create Instance

```bash
# Via Lambda Cloud web console
# Select: 2x A100 (SXM4) 80GB instance
# Add SSH key during creation
# Note: May need to wait for availability

# SSH in
ssh ubuntu@<INSTANCE_IP>
```

#### 2. Leverage Lambda Stack

Lambda pre-installs CUDA, cuDNN, and ML frameworks. However, we're using Nix for reproducibility:

```bash
# Lambda Stack is pre-installed, but we'll use Nix for our environment
# Install Nix
sh <(curl -L https://nixos.org/nix/install) --daemon
exec bash
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf

# Our Nix environment will use its own CUDA from Nix store
# This ensures exact reproducibility across platforms
```

#### 3. Setup and Train

```bash
# Same workflow as other platforms
git clone https://github.com/Laged/ssms-nix.git
cd ssms-nix
git clone https://github.com/uzh-rpg/ssms_event_cameras.git

# Download data
nix run .#dl-data

# Start training
nix develop
DATA_DIR=./data/gen4 s5-train
```

**Lambda Labs Notes:**
- A100 instances are frequently sold out
- No spot instances available
- Lambda Stack can be ignored - Nix provides complete environment

---

### Setup Guide: Vast.ai

#### 1. Find and Rent Instance

```bash
# 1. Browse Vast.ai marketplace
# 2. Filter for: A100 80GB, CUDA 11.8+, Ubuntu
# 3. Sort by price
# 4. Rent instance (note SSH command provided)

# 2. Connect
ssh root@<IP> -p <PORT>
```

#### 2. Install Nix

```bash
# Vast.ai instances vary in configuration
# Always start fresh with Nix installation

sh <(curl -L https://nixos.org/nix/install) --daemon
exec bash
echo "experimental-features = nix-command flakes" > ~/.config/nix/nix.conf
```

#### 3. Monitor for Interruptions

Vast.ai hosts can terminate instances with little notice:

```bash
# Use tmux/screen to persist sessions
sudo apt-get update && sudo apt-get install -y tmux

tmux new -s training

# In tmux session:
cd ~/ssms-nix
nix develop
DATA_DIR=./data/gen4 s5-train

# Detach: Ctrl+B then D
# Reattach after reconnecting: tmux attach -t training
```

**Vast.ai Best Practices:**
- Choose hosts with high "Reliability Score"
- Use interruptible instances only for short experiments
- Always use persistent storage options
- Set up automatic checkpoint uploads to S3/GCS

---

## Nix-Specific Cloud Optimizations

### 1. Binary Cache Setup

Speed up Nix installations on cloud instances:

```bash
# Add Nix community caches to speed up downloads
mkdir -p ~/.config/nix
cat >> ~/.config/nix/nix.conf <<EOF
experimental-features = nix-command flakes
substituters = https://cache.nixos.org https://nix-community.cachix.org
trusted-public-keys = cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY= nix-community.cachix.org-1:mB9FSh9qf2dCimDSUo8Zy7bkq5CX+/rkCWyvRCYg3Fs=
EOF
```

### 2. Persistent Nix Store

For providers with persistent storage (RunPod, TensorDock):

```bash
# Store Nix artifacts on persistent volume
sudo mkdir -p /workspace/nix-store
sudo chown -R $USER:$USER /workspace/nix-store

# Create symlink (careful - requires stopping Nix daemon first)
# This is advanced - only do if you understand Nix internals
```

### 3. Pre-build Nix Environment Locally

Build the environment locally, then upload:

```bash
# On your local machine (must be Linux or use Docker)
nix build .#devShells.x86_64-linux.default

# This creates a closure you can copy to cloud instance
# Advanced technique - requires understanding Nix closures
```

---

## Training Workflow on Cloud GPUs

### Complete Training Pipeline

```bash
# 1. SSH into instance
ssh ubuntu@<INSTANCE_IP>

# 2. Start tmux session (persist across disconnections)
tmux new -s training

# 3. Navigate to project
cd ~/ssms-nix

# 4. Enter Nix environment
nix develop

# 5. Set up Weights & Biases (for logging)
export WANDB_API_KEY="your_wandb_key"
wandb login

# 6. Start training with custom config
DATA_DIR=./data/gen4 \
DATASET=gen4 \
MODEL_SIZE=small \
GPU_IDS="[0,1]" \
BATCH_SIZE_PER_GPU=6 \
WANDB_PROJECT=ssms_event_cameras \
WANDB_GROUP=cloud_training \
s5-train

# 7. Monitor progress
# - Detach from tmux: Ctrl+B then D
# - Reattach: tmux attach -t training
# - Monitor GPUs: watch -n 1 nvidia-smi
# - View W&B dashboard: https://wandb.ai
```

### Checkpointing Strategy

Our PyTorch Lightning setup automatically saves checkpoints:

```bash
# Checkpoints saved to:
lightning_logs/version_0/checkpoints/
├── epoch=0-step=1000.ckpt
├── epoch=1-step=2000.ckpt
├── last.ckpt
└── best.ckpt  # Best validation performance

# To resume from checkpoint after interruption:
# Lightning automatically resumes from last.ckpt if present
# Just re-run the same training command
```

### Remote Monitoring

```bash
# Monitor via W&B (recommended)
# - Real-time metrics
# - GPU utilization
# - Loss curves
# - Model predictions

# Monitor via TensorBoard (alternative)
tensorboard --logdir lightning_logs --host 0.0.0.0 --port 6006

# SSH tunnel to view locally:
# On local machine:
ssh -L 6006:localhost:6006 ubuntu@<INSTANCE_IP>
# Open: http://localhost:6006
```

---

## Cost Optimization Strategies

### 1. Use Spot/Preemptible Instances

**TensorDock Spot:** $0.67/hr vs $1.42/hr regular (53% savings)

**Requirements:**
- Robust checkpointing (we have this via Lightning)
- Flexible timeline (can tolerate interruptions)
- Monitoring scripts to auto-restart

**Setup Auto-restart:**
```bash
# Create restart script
cat > ~/restart_training.sh <<'EOF'
#!/bin/bash
cd /home/ubuntu/ssms-nix
source /nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh
nix develop --command bash -c "DATA_DIR=./data/gen4 s5-train"
EOF

chmod +x ~/restart_training.sh

# Run in tmux so it persists
tmux new -s training ~/restart_training.sh
```

### 2. Train Gen1 First

Gen1 requires only 1x A100 vs 2x for Gen4:
- Validate your workflow
- Test hyperparameters
- Save ~50% on GPU costs
- Then scale to Gen4

### 3. Use Mixed Precision (Already Enabled)

Our setup uses PyTorch's automatic mixed precision:
- Faster training
- Lower memory usage
- Potentially slightly lower accuracy (negligible for this model)

### 4. Resume from Pre-trained Checkpoints

Instead of training from scratch:

```bash
# Fine-tune from official checkpoint
wget https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen4_small.ckpt

# Resume training with lower learning rate
# Modify train command to load checkpoint
# This can reduce training time by 50-75%
```

### 5. Hyperparameter Sweep Locally First

Use your local machine (or cheap instances) for:
- Data preprocessing validation
- Hyperparameter search (small scale)
- Code debugging

Only move to 2x A100s for final full-scale training.

---

## Troubleshooting Cloud Deployments

### Issue: "CUDA out of memory"

**Cause:** Batch size too large for available VRAM

**Solution:**
```bash
# Reduce batch size per GPU
BATCH_SIZE_PER_GPU=4 s5-train  # Instead of default 6

# Or use gradient accumulation (in config)
# This simulates larger batch size with smaller memory
```

### Issue: "Nix installation fails"

**Cause:** Insufficient disk space or permissions

**Solution:**
```bash
# Check disk space
df -h

# Ensure at least 20GB free in /nix
# If needed, add additional volume

# For permission errors:
sudo chown -R $USER:$USER /nix
```

### Issue: "Training very slow on cloud GPU"

**Cause:** Slow data loading, network I/O bottleneck

**Solution:**
```bash
# 1. Ensure data is on local SSD, not network mount
df -h ./data

# 2. Increase num_workers (already optimized in our config)
# 3. Check GPU utilization
nvidia-smi dmon -s u

# Should show >80% GPU util during training
# If low, it's a data pipeline issue
```

### Issue: "Connection lost during training"

**Solution:**
```bash
# Always use tmux/screen
tmux new -s training
# Or
screen -S training

# If disconnected, reconnect and reattach:
tmux attach -t training
```

### Issue: "Spot instance terminated mid-training"

**Solution:**
```bash
# Re-run training command
# Lightning auto-resumes from last checkpoint
DATA_DIR=./data/gen4 s5-train

# Check logs to confirm resume:
# Should see: "Resuming from checkpoint: lightning_logs/version_X/checkpoints/last.ckpt"
```

---

## Recommendations

### For Budget-Constrained Projects
1. **Primary:** TensorDock Spot ($0.67/hr) - **$64.32 for Gen4**
2. **Backup:** Hyperstack ($0.95/hr) - $91.20 for Gen4
3. **Strategy:** Use spot for exploration, switch to on-demand for final run

### For Production/Research
1. **Primary:** RunPod Secure Cloud ($1.89/hr) - Reliability > cost
2. **Backup:** Hyperstack ($0.95/hr) - Good balance
3. **Strategy:** RunPod for critical deadlines, Hyperstack for iteration

### For Experimentation
1. **Primary:** Lambda Labs (if available) - Great DX
2. **Backup:** RunPod Community Cloud
3. **Strategy:** Use Gen1 dataset (1x A100) to validate approach first

---

## Quick Reference

### Cloud Provider URLs
- **Hyperstack:** https://www.hyperstack.cloud/a100
- **TensorDock:** https://tensordock.com
- **RunPod:** https://www.runpod.io
- **Lambda Labs:** https://lambdalabs.com/service/gpu-cloud
- **Vast.ai:** https://vast.ai

### Training Commands Quick Reference

```bash
# Gen4 (2x A100, default settings)
DATA_DIR=./data/gen4 s5-train

# Gen1 (1x A100, default settings)
DATA_DIR=./data/gen1 DATASET=gen1 GPU_IDS=0 s5-train

# Custom configuration
DATA_DIR=./data/gen4 \
  DATASET=gen4 \
  MODEL_SIZE=base \
  GPU_IDS="[0,1]" \
  BATCH_SIZE_PER_GPU=6 \
  WANDB_PROJECT=my_project \
  s5-train

# Resume from interruption
# (Just re-run the same command - Lightning auto-resumes)
DATA_DIR=./data/gen4 s5-train
```

### Nix Commands Quick Reference

```bash
# Enter development shell
nix develop

# Run training without entering shell
nix run .#train

# Download datasets
nix run .#dl-data

# Show environment info
nix run .#info
```

---

## Conclusion

**Recommended Setup for Most Users:**

1. **Provider:** Hyperstack ($0.95/hr per A100)
2. **Dataset:** Start with Gen1 (1x A100, $34.20 total)
3. **Monitoring:** Weights & Biases
4. **Session:** tmux for persistence
5. **Storage:** Download datasets directly to instance

**Total Cost for Full Pipeline:**
- Gen1 validation run (36 hours): ~$34.20
- Gen4 production run (48 hours): ~$91.20
- **Total: ~$125.40** for complete training pipeline

**Budget Alternative (Spot Instances):**
- Gen1 on TensorDock Spot: ~$24.12
- Gen4 on TensorDock Spot: ~$64.32
- **Total: ~$88.44** (risk of interruption)

The Nix-based approach ensures your environment is **100% reproducible** across any cloud provider, eliminating the "it works on my machine" problem.

Happy Training! 🚀
