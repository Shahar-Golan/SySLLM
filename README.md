# SySLLM: Synthesized Summarization using Large Language Models for RL agents

Train reinforcement learning agents and generate natural language summaries of their behavior using large language models.

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This repository provides code for training RL agents on **MiniGrid** and **Crafter** environments, with integrated LLM-based policy summarization using GPT-4.

### Key Features

- 🎮 **Two RL Environments**: MiniGrid (grid-world) and Crafter (survival)
- 🤖 **Multiple Algorithms**: Stable-Baselines3 (PPO) and DreamerV3
- 💬 **LLM Integration**: GPT-4 for natural language policy summaries
- 📊 **Experience Captioning**: Convert agent observations to natural language
- 📈 **Experiment Tracking**: WandB integration for monitoring
- 🎯 **Custom Agents**: Hunter, Builder, Explorer reward functions

---

## ⚠️ Important: Two Separate Environments

This repository requires **two different environments** due to incompatible dependencies:

| Environment | Use For | Key Dependencies | Env Name |
|-------------|---------|------------------|----------|
| **MiniGrid** | Grid-world tasks with SB3 | `gymnasium`, `minigrid`, `numpy>=1.24` | `sysllm_minigrid` |
| **Crafter** | Survival tasks with DreamerV3 | `gym==0.22.0`, `crafter`, `numpy==1.23.5` | `sysllm_crafter` |

**Why two environments?** MiniGrid requires the newer `gymnasium` package, while Crafter (especially with DreamerV3) requires the legacy `gym==0.22.0`. These are incompatible.

**Solution**: Create both environments. Choose the one you need for your experiments, or install both!

---

## 🚀 Quick Start

### MiniGrid Setup

```bash
# 1. Clone repository
git clone https://github.com/saharad1/SySLLM.git
cd SySLLM

# 2. Create conda environment
conda env create -f environments/minigrid.yml

# 3. Activate environment
conda activate sysllm_minigrid

# 4. Download spaCy model
python -m spacy download en_core_web_sm
```

### Crafter Setup

```bash
# 1. Clone repository
git clone https://github.com/yourusername/SySLLM.git
cd SySLLM

# 2. Clone DreamerV3
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch

# 3. Create conda environment
conda env create -f environments/crafter.yml

# 4. Activate environment
conda activate sysllm_crafter

# 5. Install DreamerV3
cd dreamerv3_torch && pip install -e . && cd ..

# 6. Download spaCy model
python -m spacy download en_core_web_sm
```

### Train Your First Agent

**MiniGrid:**
```bash
conda activate sysllm_minigrid
python -m minigrid.train
```

**Crafter:**
```bash
conda activate sysllm_crafter
python -m crafter.train
```

📖 **See [QUICKSTART.md](QUICKSTART.md) for a 5-minute walkthrough!**

---

## 📋 Installation

### Prerequisites

- **Conda** (Miniconda or Anaconda)
- **Python 3.10**
- **Git**
- (Optional) CUDA-compatible GPU for faster training

### Manual Setup (Recommended)

#### For MiniGrid

```bash
# Create environment
conda env create -f environments/minigrid.yml
conda activate sysllm_minigrid

# Install spaCy model
python -m spacy download en_core_web_sm
```

#### For Crafter (with DreamerV3)

```bash
# Clone DreamerV3
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch

# Create environment
conda env create -f environments/crafter.yml
conda activate sysllm_crafter

# Install DreamerV3
cd dreamerv3_torch && pip install -e . && cd ..

# Install spaCy model
python -m spacy download en_core_web_sm
```

### Alternative: Using pip (without conda)

```bash
# For MiniGrid
python3.10 -m venv venv_minigrid
source venv_minigrid/bin/activate
pip install -r environments/requirements_minigrid.txt

# For Crafter
python3.10 -m venv venv_crafter
source venv_crafter/bin/activate
pip install -r environments/requirements_crafter.txt
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch
cd dreamerv3_torch && pip install -e . && cd ..
```

📖 **See [INSTALL.md](INSTALL.md) for detailed installation instructions and troubleshooting.**

---

## 📂 Project Structure

```
SySLLM/
├── minigrid/              # MiniGrid training & evaluation
│   ├── train.py          # Train PPO agents
│   ├── eval.py           # Evaluate agents
│   ├── build_experience.py  # Build experience dataset
│   └── utils/            # MiniGrid utilities
│
├── crafter/              # Crafter training & evaluation
│   ├── train.py          # Train PPO agents
│   ├── eval_dreamer.py   # DreamerV3 evaluation
│   ├── record.py         # Record gameplay
│   ├── summarize_experience.py  # Generate summaries
│   ├── agents/           # Custom agents (Hunter, Builder, Explorer)
│   └── utils/            # Crafter utilities (captioning, prompts)
│
├── shared/               # Shared utilities (both environments)
│   ├── summarize.py      # LLM summarization
│   ├── choose_summary.py # Summary selection
│   └── eval_summaries.py # Summary evaluation
│
└── environments/         # Environment configurations
    ├── minigrid.yml      # Conda env for MiniGrid
    ├── crafter.yml       # Conda env for Crafter
    ├── requirements_minigrid.txt
    └── requirements_crafter.txt
```

📖 **See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for complete code organization.**

---

## 🎮 Usage

### Complete Workflow

```
1. Train Agent → 2. Build Experience → 3. Generate LLM Summary
```

### MiniGrid Workflow

```bash
# Activate environment
conda activate sysllm_minigrid

# 1. Train agent
python -m minigrid.train

# 2. Build experience dataset
python -m minigrid.build_experience

# 3. Generate LLM summary (requires OpenAI API key)
export OPENAI_API_KEY="sk-your-key"
python -m shared.summarize
```

### Crafter Workflow

```bash
# Activate environment
conda activate sysllm_crafter

# 1. Train agent
python -m crafter.train

# 2. Record gameplay with captions
python -m crafter.record

# 3. Generate LLM summary
export OPENAI_API_KEY="sk-your-key"
python -m crafter.summarize_experience
```

### Available Environments

**MiniGrid:**
- `MiniGrid-Unlock-v0` - Simple key-door task
- `MiniGrid-ModGridUnlock-v0` - Larger grid variant
- `MiniGrid-LavaGapS7-v0` - Navigate around lava
- `MiniGrid-Dynamic-Obstacles-8x8-v0` - Moving obstacles
- More environments in `minigrid/train.py`

**Crafter:**
- Survival environment with 22 achievements
- Custom agent types: DEFAULT, HUNTER, BUILDER, EXPLORER
- Configurable in `crafter/train.py`

---

## 🔧 Configuration

### MiniGrid Config

Edit configurations in `minigrid/train.py`:

```python
config = {
    "run": {
        "total_timesteps": 6e5,
        "wandb_track": "online",  # or "disabled"
    },
    "env": {
        "env_id": "MiniGrid-Unlock-v0",
        "n_envs": 8,  # Parallel environments
    },
    "hyperparameters": {
        "learning_rate": 1e-4,
        "batch_size": 64,
    }
}
```

### Crafter Config

Edit in `crafter/train.py`:

```python
# Agent type selection
agent_type = AgentType.HUNTER  # or BUILDER, EXPLORER, DEFAULT

# Environment settings
env_kwargs = {
    "area": (64, 64),  # World size
    "view": (9, 9),    # Agent view
}
```

---

## 🤖 LLM Summarization (Optional)

Generate natural language summaries of agent behavior using GPT-4.

### Setup

```bash
export OPENAI_API_KEY="sk-your-key-here"
```

Or add to your shell config (`~/.bashrc` or `~/.zshrc`):
```bash
echo 'export OPENAI_API_KEY="sk-your-key"' >> ~/.bashrc
```

### Generate Summaries

The LLM will analyze agent trajectories and generate:
- Behavioral patterns
- Decision-making strategies
- Performance metrics
- Natural language policy descriptions

**Note:** This uses the OpenAI API and incurs costs. Test with small datasets first.

---

## 📊 Monitoring Training

### TensorBoard

```bash
tensorboard --logdir wandb_models_logs/
# Open http://localhost:6006
```

### Weights & Biases

```bash
wandb login  # First time only
```

Training metrics automatically sync to your WandB dashboard when `wandb_track: "online"`.

---

## 🐛 Troubleshooting

### Common Issues

**"Cannot import gymnasium" or "Cannot import gym"**
- Check you're in the correct environment:
  - MiniGrid → `conda activate sysllm_minigrid`
  - Crafter → `conda activate sysllm_crafter`

**"ModuleNotFoundError: dreamerv3_torch"**
```bash
git clone https://github.com/NM512/dreamerv3-torch.git dreamerv3_torch
conda activate sysllm_crafter
cd dreamerv3_torch && pip install -e . && cd ..
```

**Out of memory errors**
- Reduce `n_envs` (e.g., 8 → 4)
- Reduce `batch_size` (e.g., 64 → 32)

**OpenAI API errors**
- Verify API key is set: `echo $OPENAI_API_KEY`
- Check API credit balance
- Ensure key has proper permissions

### Getting Help

- See [INSTALL.md](INSTALL.md) for detailed installation help
- Check [GitHub Issues](https://github.com/yourusername/SySLLM/issues)
- Create a new issue with error details

---

## 📄 Citation

If you use this code in your research, please cite:

```bibtex
@misc{admoni2025sysllm,
      title={From Actions to Words: Towards Abstractive-Textual Policy Summarization in RL}, 
      author={Sahar Admoni and Assaf Hallak and Yftah Ziser and Omer Ben-Porat and Ofra Amir},
      year={2025},
      eprint={2503.10509},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2503.10509}, 
}
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

This project builds on:
- [Gymnasium](https://gymnasium.farama.org/) - RL environment API
- [MiniGrid](https://minigrid.farama.org/) - Grid-world environments
- [Crafter](https://github.com/danijar/crafter) - Survival environment
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) - RL algorithms
- [DreamerV3-Torch](https://github.com/NM512/dreamerv3-torch) - World model RL
- [OpenAI GPT-4](https://openai.com/) - Language models

---

## 📞 Contact

- **Author**: Sahar Admoni
- **Email**: saharad@campus.technion.ac.il
- **GitHub**: https://github.com/saharad1/SySLLM
