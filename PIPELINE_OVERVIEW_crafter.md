# SySLLM Pipeline Overview: From Training to Summary (Crafter)

## Executive Summary
The SySLLM pipeline for Crafter converts trained RL agent behavior into natural language policy summaries through three distinct stages:
1. **Training** - Train PPO agent in the Crafter environment
2. **Recording** - Run trained agent and collect raw behavior with experience data
3. **Summarization** - Send logs to GPT-4 with specialized system prompts to generate policy insights

---

## STAGE 1: TRAINING (Agent Training)

**File**: `crafter_local/train.py`  
**Command**: `python -m crafter_local.train`

### Sub-steps:

1. **Environment Initialization**
   - Load config from `environments/crafter.yml`
   - Create Crafter environment with specified parameters
   - Load environment configuration (env_kwargs, max_steps, normalization)

2. **Model Creation**
   - Initialize PPO agent with environment
   - Set up training loop with configured hyperparameters

3. **Training Loop**
   - Collect experiences from environment interactions
   - Update model policy based on collected trajectories
   - Log training metrics (episode rewards, success rates, etc.)
   - Save checkpoints periodically

### Output:
- Trained model checkpoint
- Training logs and metrics
- Best model saved for inference

---

## STAGE 2: RECORDING (Experience Collection)

**File**: `crafter_local/record.py`  
**Command**: `python -m crafter_local.record`

### Sub-steps:

#### 2.1: Environment Setup
- Load config.yml and trained model
- Initialize Crafter environment
- Load trained PPO model from checkpoint

#### 2.2: Directory & Experience Initialization
- Create directory: `experience_dir/{REWARD_TYPE}/exp_{timestamp}_reward_{REWARD_TYPE}/`
- Initialize experience data structures
- Set up logging for trajectory collection

#### 2.3: Episode Recording Loop
**For each episode:**

1. **Episode Initialization**
   - Reset environment
   - Initialize episode statistics

2. **Step Execution Loop** (until done)
   
   a) **Observe Current State**
      - Get observation from environment
   
   b) **Get Action from Model**
      - `action, _ = model.predict(obs, deterministic=True)`
      - Use trained policy deterministically

   c) **Collect Experience Data**
      - Record: observation, action, reward, done flag
      - Log step information

   d) **Execute Action**
      - `obs, reward, done, info = env.step(action)`
      - Update episode statistics

3. **Episode Termination**
   - When done (goal reached or max_steps exceeded)
   - Save episode summary
   - Log: episode length, episode reward

#### 2.4: Files Generated
```
experience_dir/{REWARD_TYPE}/exp_{timestamp}_reward_{REWARD_TYPE}/
├── experience_steps.csv          # Trajectory data (rows = steps)
├── episode_stats.json            # Episode-level metrics
└── [additional logged data]
```

### Key Insight on "Recording Experience":
- Collects what the agent observes and does in the Crafter environment
- Records actions and resulting rewards
- Creates machine-readable logs of agent behavior
- This raw trajectory data is prepared for LLM analysis in Stage 3

---

## STAGE 3: SUMMARIZATION (LLM Analysis)

**File**: `crafter_local/summarize_experience.py`  
**Command**: `python -m crafter_local.summarize_experience --exp-dir "experience_dir\DEFAULT\exp_260627_201515_reward_DEFAULT"`

### Sub-steps:

#### 3.1: Data Loading
- Read experience data from saved directory
- Parse all recorded steps and episodes into structured format

#### 3.2: Prepare Trajectory Narrative
- Build comprehensive narrative of agent behavior
- Organize by episodes and steps
- Include observations, actions, and rewards

#### 3.3: Create System Prompt
- Generate specialized prompt for LLM analysis
- Include environment-specific instructions for Crafter domain
- Specify analysis focus areas (strategies, patterns, efficiency)

#### 3.4: Send to LLM (GPT-4)
- Concatenate full trajectory with system prompt
- Send to OpenAI API
- Receive policy summary

### Output:
- Comprehensive text summary of agent policy
- Identified patterns and strategies
- Performance analysis
- Recommendations based on observed behavior

---

## Quick Command Reference

### Crafter Workflow (Full Pipeline)

```powershell
# Activate virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\venv_crafter\Scripts\Activate.ps1"

# Login to Weights & Biases (for experiment tracking)
wandb login

# Stage 1: Train agent
python -m crafter_local.train

# Stage 2: Record experience from trained agent
python -m crafter_local.record

# Stage 3: Summarize experience with LLM
python -m crafter_local.summarize_experience --exp-dir "experience_dir\DEFAULT\exp_260627_201515_reward_DEFAULT"
```

---

## Environment Configuration

**Config File**: `environments/crafter.yml`

Contains all environment-specific parameters:
- Action space definition
- Reward structure
- Maximum episode length
- Environment normalization settings

---

## File Structure

```
crafter_local/
├── train.py                # Training script
├── record.py               # Experience recording script
├── summarize_experience.py # LLM summarization script
├── eval.py                 # Evaluation utilities
├── agents/                 # Agent definitions and configurations
├── utils/                  # Helper utilities
└── __init__.py

environments/
├── crafter.yml            # Crafter environment config
├── requirements_crafter.txt # Dependencies

experience_dir/             # Recorded experiences
└── [REWARD_TYPE]/
    └── exp_[timestamp]_reward_[REWARD_TYPE]/
        ├── experience_steps.csv
        └── [additional data]
```
