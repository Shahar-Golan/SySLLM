# SySLLM Pipeline Overview: From Inference to Summary

## Executive Summary
The SySLLM pipeline converts trained RL agent behavior into natural language policy summaries through three distinct stages:
1. **Inference** - Run trained agent and collect raw behavior
2. **Experience Building** - Convert raw data to structured trajectory logs with text descriptions
3. **Summarization** - Send logs to GPT-4 with specialized system prompts to generate policy insights

---

## STAGE 1: INFERENCE (Agent Execution)

**File**: `minigrid_local/eval.py`  
**Command**: `python -m minigrid_local.eval --best-model-path <path> --num-episodes 500 --max-steps 70`

### Sub-steps:

1. **Environment Initialization**
   - Load config.yaml from run directory
   - Create MiniGrid environment with specified env_id
   - Load environment configuration (env_kwargs, max_steps, normalization)
   - Apply VecNormalize if configured

2. **Model Loading**
   - Load PPO model from best_model.zip
   - Initialize with environment wrapper

3. **Episode Execution Loop** (for each of N episodes)
   - Reset environment → get initial observation
   - **Step Loop** (deterministic, no randomness):
     - Get action from model: `model.predict(obs, deterministic=True)`
     - Execute action in environment
     - Collect: reward, done flag, observation
     - Accumulate cumulative reward
   - Log episode metrics: mean_reward, std_reward, success_rate, etc.

### Output:
- Episode metrics printed to console
- (Optional) Video files in `eval_videos/` if `record_agent=True`
- **No trajectory logs yet** - just performance metrics

---

## STAGE 2: EXPERIENCE BUILDING (Trajectory Collection with Text)

**File**: `minigrid_local/build_experience.py`  
**Command**: `python -m minigrid_local.build_experience --run-path <path> --num-episodes 50 --max-steps 50 --mode optimal`

### Sub-steps:

#### 2.1: Environment Setup
- Load config.yaml and trained model (same as Stage 1)
- **Apply Text Wrapper** (CRITICAL):
  - Wrap environment with `MinigridTextObservationWrapperFull`
  - This converts image-based observations into natural language descriptions
  - Text wrapper decodes grid cells:
    ```
    "red key at (3, 5)"
    "blue door (opened) at (7, 8)"
    "grey walls at [(0,0), (0,1), ...]"
    ```
  - Text observations describe things from agent perspective
  - **Agent position assumed at center** of observation window
  - Text includes: object type, color, position relative to agent, distance in tiles

#### 2.2: Directory & CSV Initialization
- Create directory: `experiences/experience-{timestamp}-ep_{num_episodes}-mode_{mode}/`
- Initialize CSV file: `experience_steps.csv`
- CSV Header: `["Episode", "Step", "Textual Observation", "Next Action", "Image Filename", "Cumulative Reward"]`

#### 2.3: Episode Collection Loop
**For each episode (1 to num_episodes):**

1. **Episode Initialization**
   - Reset environment
   - Get textual observation from wrapper: `env.get_attr("get_text_observation")[0]()`
   - Initialize: ep_num, ep_step=1, ep_reward=0

2. **Step Execution Loop** (until done)
   
   a) **Get Current Textual Observation**
      - Already obtained from wrapper

   b) **Get Action from Model**
      - `action, _ = model.predict(obs_model, deterministic=True)`
      - Mode can affect action selection:
        - `"optimal"`: Use model deterministically (default)
        - `"random"`: Sample from action space
        - `"partially_random_0.2"`: 20% random, 80% model
        - `"pattern"`: Pre-defined sweeping pattern

   c) **Translate Action to Text**
      - Convert action index to English description
      - File: `minigrid_local/utils/translate_actions.py`
      - Examples: "move forward", "turn left", "pick up", "toggle", "drop"

   d) **Save Step Data to CSV**
      - Row: `[episode_num, step_count, textual_obs, action_text, image_filename, cumulative_reward]`
      - Also save PNG image: `image_episode_{ep}_{step}.png`
      - Render environment to RGB and save as PNG

   e) **Execute Action**
      - `obs_model, reward, done, info = env.step(action)`
      - Update: ep_step += 1, ep_reward += reward

3. **Episode Termination**
   - When done (goal reached or max_steps exceeded)
   - Save final step with "DONE EPISODE" marker
   - Log: episode length, episode reward

#### 2.4: Files Generated
```
trained_agent_minigrid/run-{run_id}/experiences/experience-{timestamp}-ep_50-mode_optimal/
├── experience_steps.csv          # Trajectory data (rows = steps)
├── image_episode_1_step_1.png    # Visual state at each step
├── image_episode_1_step_2.png
├── ...
└── image_episode_50_step_50.png
```

### CSV Example:
```
Episode,Step,Textual Observation,Next Action,Image Filename,Cumulative Reward
1,1,"red key at (3,5), blue door (opened) at (7,8), grey walls at [...]",move forward,image_episode_1_step_1.png,0.0
1,2,"red key at (2,5), blue door (opened) at (8,8), grey walls at [...]",turn left,image_episode_1_step_2.png,0.0
1,3,"red key at (2,4), blue door (opened) at (9,8), grey walls at [...]",move forward,image_episode_1_step_3.png,0.0
...
1,30,"agent has reached goal",<blank>,<null>,1.0
```

### Key Insight on "Building Experience":
**You don't use an LLM here**. You're just:
- Collecting what the agent observes (text + image)
- Recording what actions it takes
- Recording reward feedback
- Creating a machine-readable log of agent behavior

This is raw trajectory data in CSV format - the LLM work comes in Stage 3.

---

## STAGE 3: SUMMARIZATION (LLM Analysis)

**File**: `shared/summarize.py`  
**Command**: `python -m shared.summarize --run-path <path>`

### Sub-steps:

#### 3.1: Data Loading
- Read CSV file: `experience_steps.csv`
- Parse all rows into dict organized by episode:
  ```python
  exp_episodes_data = {
    "1": [step1_dict, step2_dict, ...],
    "2": [step1_dict, step2_dict, ...],
  }
  ```

#### 3.2: Concatenate Trajectory Into Single String
Function: `concatenate_experience(exp_episodes_data)`

- Iterate through all episodes and steps
- Build single narrative string:
  ```
  Episode 1, Step 1: red key at (3,5), blue door (opened) at (7,8), grey walls at [...]
  Next Action: move forward
  
  Episode 1, Step 2: red key at (2,5), blue door (opened) at (8,8), grey walls at [...]
  Next Action: turn left
  
  ...
  Episode 1, Step 30: agent has reached goal
  Next Action: 
  Episode Ended
  ```

#### 3.3: Create System Prompt
Function: `create_prompt()`

**System Prompt Structure** (from `shared/summarize.py`):

```
GENERAL INSTRUCTIONS:
• Generate comprehensive summary of RL agent's policy
• Highlight key strategies, objectives, patterns
• Focus on:
  - Recurring patterns & behaviors specific to THIS agent
  - Detailed decision-making processes
  - Efficiency in identifying/interacting with relevant objects
  - Methods used to solve tasks
  - Performance comparison across episodes
  - Quantitative metrics (steps, success rate)
  - Navigation strategies
  - Analysis of agent field of vision influence

ENVIRONMENT DESCRIPTION:
• Goal: Maximize cumulative reward by opening the door
• Agent's fixed position: (5,19) [center of observation window]
• Max episode length: 30-50 steps
• Performance metrics: steps to complete, cumulative reward

INTERPRETATION INSTRUCTIONS:
• If next action is blank → episode ended successfully
• Use cumulative reward to analyze performance
• Follow agent's observations to understand behavior

OUTPUT INSTRUCTIONS:
• Concise summary (max 300 tokens)
• Formatted for non-technical individuals
• Avoid general statements
• Focus on specific insights from agent behavior
• Include quantitative metrics
```

**Multiple prompt versions exist** in `create_prompt()`:
- `policy_prompt`: Basic red/blue door opening
- `policy_prompt_2-4`: More detailed versions
- `policy_prompt_red_blue`: Two-door sequential task
- `policy_prompt_lava_gap`: Obstacle avoidance
- `policy_prompt_dynamic_obstacles`: Moving obstacles
- Different versions tailor analysis to environment specifics

#### 3.4: Build Full Prompt for GPT
```python
experience_to_gpt = system_prompt + concatenated_trajectory_string
```

This combines:
1. Instructions on what to analyze
2. Environment context
3. Full trajectory log (all episodes, all steps)

#### 3.5: Count Input Tokens
- Use `tiktoken` encoder for "gpt-4-turbo"
- Count tokens in full prompt
- This will be large: typically 5,000-15,000+ tokens (due to full trajectory)

#### 3.6: Call OpenAI API
Function: `send_gpt(trajectory_prompt)`

```python
completion = openai.chat.completions.create(
    model="gpt-4-turbo",
    messages=[{"role": "user", "content": trajectory_prompt}],
    temperature=0.2,  # Low temperature = deterministic, focused output
)
summary = completion.choices[0].message.content
```

**Key parameters:**
- **Model**: gpt-4-turbo (advanced reasoning)
- **Temperature**: 0.2 (low = deterministic, not creative)
- **No system role**: All instructions in user message

#### 3.7: Process Output
- Extract summary from response
- Count output tokens using tiktoken
- Calculate total tokens: input + output

#### 3.8: Log Results to CSV
Function: `summarize_experience()`

- File: `experience_summaries.csv`
- Header: `["Prompt", "Summary", "Input tokens", "Output tokens", "Total tokens"]`
- Row: `[system_prompt, gpt_summary, token_count_input, token_count_output, token_count_total]`

#### 3.9: Output
```
================================================================================
POLICY SUMMARY
================================================================================
[GPT-4's analysis of agent's policy - 200-300 tokens typically]

Key insights might include:
- Agent quickly identifies keys and doors
- Prefers direct paths when available
- Success rate: 85% over 50 episodes
- Average steps to completion: 12.3
- Notable pattern: Always turns left first before exploring

================================================================================
Summary saved to: trained_agent_minigrid/run-.../experiences/experience-.../experience_summaries.csv
```

---

## Data Flow Visualization

```
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 1: INFERENCE (eval.py)                                    │
│ ─────────────────────────────────────────────────────────────── │
│ Load Model → Execute N Episodes (deterministic) → Collect Stats │
│                                                                  │
│ Output: Performance metrics (mean_reward, success_rate, etc.)    │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ↓
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 2: EXPERIENCE BUILDING (build_experience.py)              │
│ ─────────────────────────────────────────────────────────────── │
│                                                                  │
│  For each episode:                                              │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ Reset Env → Apply Text Wrapper                           │  │
│  │                                                          │  │
│  │ For each step:                                           │  │
│  │ ├─ Get Textual Observation from wrapper                 │  │
│  │ ├─ Get Action from Model (deterministic)                │  │
│  │ ├─ Translate Action to English text                     │  │
│  │ ├─ Render environment to PNG                            │  │
│  │ ├─ Save to CSV: [ep, step, text_obs, action, img, rew] │  │
│  │ └─ Execute action in env                                │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
│ Output:                                                         │
│   experience_steps.csv  ← Rows: one per step (all episodes)    │
│   image_*.png           ← Visual snapshots                      │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ↓
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 3: SUMMARIZATION (summarize.py)                           │
│ ─────────────────────────────────────────────────────────────── │
│                                                                  │
│  1. Load & Parse CSV                                            │
│  2. Concatenate all steps into single narrative string          │
│  3. Load system prompt (policy analysis instructions)           │
│  4. Combine: system_prompt + trajectory_string                 │
│  5. Count input tokens                                          │
│  6. Send to OpenAI GPT-4-turbo (temp=0.2)                      │
│  7. Receive summary from GPT                                    │
│  8. Count output tokens                                         │
│  9. Save to experience_summaries.csv                            │
│ 10. Print summary                                               │
│                                                                  │
│ Output:                                                         │
│   experience_summaries.csv  ← GPT summary + token counts       │
│   Console output           ← Human-readable summary             │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

### Why Stage 2 ("Build Experience") Exists
1. **Decouples training from analysis**: Can generate multiple summaries from single run
2. **Text conversion**: Converts image observations to LLM-digestible text
3. **Reproducibility**: Saves trajectory to CSV - can re-summarize with different prompts
4. **Cost control**: Only call expensive GPT API once trajectory is finalized

### Text Wrapper Purpose
- MiniGrid environment gives pixel/grid observations
- Text wrapper converts to natural language descriptions
- GPT-4 can't interpret raw pixel arrays, needs text
- Text describes objects relative to agent perspective

### Why Full Trajectories in Prompt
- GPT needs to see **all episodes** to understand agent's policy
- Seeing single episode isn't enough to identify patterns
- GPT analyzes: recurring behaviors, success patterns, decision triggers
- Full trajectory (50 episodes × 30 steps = 1500+ steps) gives rich signal

### System Prompt Customization
- Different environments need different prompts
- Prompt tells GPT what to focus on (e.g., door colors, navigation strategy, field of vision)
- Temperature=0.2 ensures consistent, focused analysis
- Max tokens kept to 300 to force conciseness

---

## Example Complete Pipeline Execution

```powershell
# Step 1: Train agent (not shown, pre-trained model exists)

# Step 2: Run inference to collect performance metrics
python -m minigrid_local.eval `
  --best-model-path "trained_agent_minigrid/run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v/best_model" `
  --num-episodes 500 `
  --max-steps 70

# Output: Performance statistics

# Step 3: Build trajectory experience
python -m minigrid_local.build_experience `
  --run-path "trained_agent_minigrid/run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v" `
  --num-episodes 50 `
  --max-steps 50 `
  --mode optimal

# Output: experience_steps.csv (1500+ rows), 50 PNG images

# Step 4: Summarize with GPT
python -m shared.summarize `
  --run-path "trained_agent_minigrid/run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v"

# Output: 
# - experience_summaries.csv with GPT analysis
# - Console summary: "Agent's policy appears to prioritize..."
# - Token usage: ~8000 input, ~250 output, ~8250 total
```

---

## System Prompts Location & Examples

**File**: `shared/summarize.py` → `create_prompt()` function

Available prompts:
- `policy_prompt` (lines ~220)
- `policy_prompt_2` (lines ~260)
- `policy_prompt_3` (lines ~300)
- `policy_prompt_4` (lines ~350)
- `policy_prompt_red_blue` (lines ~450)
- `policy_prompt_lava_gap` (lines ~520)
- `policy_prompt_dynamic_obstacles` (lines ~600)
- `policy_prompt_simple_crossing` (lines ~670)

Each tailored to specific MiniGrid environment variant.

---

## Token & Cost Analysis

**Typical costs per summarization:**
- Input: 8,000-12,000 tokens (full trajectory)
- Output: 200-300 tokens (summary)
- GPT-4-turbo pricing: ~$0.01/1K input, ~$0.03/1K output
- Cost per summarization: ~$0.09 - $0.15

**Token breakdown:**
- System prompt: ~400 tokens
- 50 episodes × 30 steps × ~3 tokens per step: ~4,500 tokens
- Total: ~4,900 tokens (actual varies with text length)

---

## Troubleshooting

| Issue | Likely Cause | Solution |
|-------|-------------|----------|
| "OPENAI_API_KEY not set" | Missing env var | Set OPENAI_API_KEY or .env file |
| No experience_steps.csv created | build_experience not run with save_files=True | Use `build_experience.py` script |
| Text observations all blank | Text wrapper not applied | Check MinigridTextObservationWrapperFull applied |
| Very short summary | Prompt temperature too high or truncated | Check token counting, API response |
| Agent performance looks random | Using "random" mode in build_experience | Change mode to "optimal" |

---

## Related Files

- [important_commands.md](important_commands.md) - Quick reference commands
- `minigrid_local/utils/translate_actions.py` - Action text conversion
- `minigrid_local/utils/text_wrapper.py` - Grid-to-text observation conversion
- `crafter_local/utils/prompts.py` - Crafter-specific prompts (Crafter pipeline similar)
- `shared/video_utils.py` - Optional video rendering

