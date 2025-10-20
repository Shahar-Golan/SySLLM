# Installation Guide

This guide provides detailed installation instructions for SySLLM across different platforms and scenarios.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Quick Start (Conda)](#quick-start-conda)
- [Detailed Installation](#detailed-installation)
- [Platform-Specific Instructions](#platform-specific-instructions)
- [Troubleshooting](#troubleshooting)
- [Development Installation](#development-installation)

## Prerequisites

### System Requirements

- **Operating System**: 
  - macOS 10.14+
  - Linux (Ubuntu 18.04+, CentOS 7+)
  - Windows 10/11 (with WSL2)
- **Python**: 3.8, 3.9, or 3.10
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: At least 10GB free space
- **GPU** (optional): CUDA-compatible GPU for faster training

### Software Dependencies

- **Conda** (recommended) or Python 3.8+ with pip
- **Git** for cloning repositories
- **FFmpeg** (for video recording, optional)

## Quick Start (Conda)

The fastest way to get started:

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/SySLLM.git
cd SySLLM

# 2. Clone DreamerV3
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch

# 3. Create environment
conda env create -f environment.yml

# 4. Activate environment
conda activate sysllm

# 5. (Optional) Set API key
export OPENAI_API_KEY="your-key-here"
```

## Detailed Installation

### Step 1: Install Conda (if not already installed)

#### macOS

```bash
# Download Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
bash Miniconda3-latest-MacOSX-x86_64.sh
```

#### Linux

```bash
# Download Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

#### Windows (WSL2)

```bash
# In WSL2 terminal
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

### Step 2: Clone Repositories

```bash
# Clone main repository
git clone https://github.com/yourusername/SySLLM.git
cd SySLLM

# Clone DreamerV3-Torch (required for Crafter experiments)
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch
```

### Step 3: Create Environment

#### Option A: Using Conda (Recommended)

```bash
# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate sysllm

# Verify installation
conda list
```

#### Option B: Using pip + venv

```bash
# Create virtual environment
python3.8 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install requirements
pip install -r requirements.txt
```

### Step 4: Install DreamerV3

```bash
# Navigate to dreamerv3_torch directory
cd dreamerv3_torch

# Install in editable mode
pip install -e .

# Return to main directory
cd ..
```

### Step 5: Install spaCy Language Model

```bash
# Download English language model
python -m spacy download en_core_web_sm
```

### Step 6: Install Optional Dependencies

#### FFmpeg (for video recording)

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Windows (WSL2):**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

### Step 7: Set Up API Keys

#### OpenAI API Key (for LLM features)

```bash
# Temporary (current session only)
export OPENAI_API_KEY="sk-your-key-here"

# Permanent (add to shell config)
echo 'export OPENAI_API_KEY="sk-your-key-here"' >> ~/.bashrc
source ~/.bashrc  # or ~/.zshrc for zsh
```

#### Weights & Biases (for experiment tracking)

```bash
# Login to wandb
wandb login

# Or set API key manually
export WANDB_API_KEY="your-wandb-key"
```

### Step 8: Verify Installation

```bash
# Test core packages
python -c "import gymnasium; print('✓ Gymnasium')"
python -c "import minigrid; print('✓ MiniGrid')"
python -c "import crafter; print('✓ Crafter')"
python -c "import stable_baselines3; print('✓ Stable-Baselines3')"
python -c "import torch; print('✓ PyTorch')"

# Test full installation
python -c "
import gymnasium
import minigrid
import crafter
import stable_baselines3
import torch
import transformers
print('✅ All packages installed successfully!')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
```

## Platform-Specific Instructions

### macOS (Apple Silicon - M1/M2)

For Apple Silicon Macs, use the arm64 version of Miniconda:

```bash
# Download Miniconda for ARM64
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh
bash Miniconda3-latest-MacOSX-arm64.sh

# Install environment
conda env create -f environment.yml

# PyTorch with MPS support (for GPU acceleration)
conda install pytorch torchvision -c pytorch
```

### Windows with WSL2

1. **Install WSL2**:
```powershell
# In PowerShell (Administrator)
wsl --install
```

2. **Install Ubuntu** from Microsoft Store

3. **Follow Linux installation steps** in Ubuntu terminal

### GPU Support (CUDA)

If you have an NVIDIA GPU:

```bash
# Check CUDA version
nvidia-smi

# Install PyTorch with CUDA support (example for CUDA 11.8)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Or with pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Troubleshooting

### Issue: Conda environment creation fails

```bash
# Try updating conda first
conda update -n base -c defaults conda

# Clean conda cache
conda clean --all

# Try creating environment again
conda env create -f environment.yml
```

### Issue: Module not found errors

```bash
# Reinstall package
pip install --force-reinstall package-name

# Or with conda
conda install -c conda-forge package-name
```

### Issue: DreamerV3 import errors

```bash
# Make sure dreamerv3_torch is cloned in the project root
ls dreamerv3_torch  # Should show files

# Reinstall in editable mode
cd dreamerv3_torch
pip install -e .
cd ..
```

### Issue: spaCy model not found

```bash
# Download the model again
python -m spacy download en_core_web_sm

# Or link manually
python -m spacy link en_core_web_sm en
```

### Issue: OpenCV/PIL import errors

```bash
# Reinstall with pip
pip install --force-reinstall opencv-python pillow
```

### Issue: CUDA out of memory

Reduce batch size or number of environments in your training config:

```python
config = {
    "env": {
        "n_envs": 4,  # Reduce from 8
    },
    "hyperparameters": {
        "batch_size": 32,  # Reduce from 64
    }
}
```

### Issue: Permission denied errors

```bash
# On Linux/macOS, you might need to fix permissions
chmod +x scripts/*.py

# Or run with python explicitly
python src/train_agent.py
```

## Development Installation

For development and contributing:

```bash
# Clone with submodules if any
git clone --recursive https://github.com/yourusername/SySLLM.git
cd SySLLM

# Install in editable mode
pip install -e .

# Install development dependencies
pip install pytest black flake8 mypy

# Set up pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

## Updating the Environment

### Conda

```bash
# Update environment from file
conda env update -f environment.yml --prune

# Or recreate from scratch
conda env remove -n sysllm
conda env create -f environment.yml
```

### Pip

```bash
# Update all packages
pip install --upgrade -r requirements.txt

# Or update individual package
pip install --upgrade package-name
```

## Getting Help

If you encounter issues not covered here:

1. Check existing [GitHub Issues](https://github.com/yourusername/SySLLM/issues)
2. Create a new issue with:
   - Error message (full traceback)
   - Python version: `python --version`
   - OS and hardware specs
   - Steps to reproduce
3. Join our discussion forum (if available)

## Next Steps

After installation, see [README.md](README.md) for:
- Usage examples
- Training instructions
- Configuration options
- API documentation

