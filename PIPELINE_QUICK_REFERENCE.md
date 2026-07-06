# SySLLM Pipeline Quick Reference

## Three-Stage Pipeline Summary

```
STAGE 1: INFERENCE                → STAGE 2: EXPERIENCE BUILDING      → STAGE 3: SUMMARIZATION
Run trained agent                   Collect trajectories with text     Send to GPT-4
eval.py                             build_experience.py               summarize.py

Agent executes                      For each episode:                  Load CSV trajectory
N episodes deterministically        - Get text observation            Concatenate into string
Collects performance               - Get action from model            Apply system prompt
metrics only                       - Translate action to text         Send to GPT-4-turbo
                                  - Save all to CSV                  Get policy summary
                                  - Save visual snapshot             Log to CSV
                                                                     Print summary
```

---

## Data Transformation at Each Stage

### STAGE 1 → Output Format
```
Raw agent execution metrics
└─ Mean reward: 0.82
└─ Std reward: 0.15
└─ Success rate: 82%
└─ Mean steps: 12.3
```

### STAGE 2 → Output Format
```
experience_steps.csv:
Episode | Step | Textual Observation | Next Action | Image Filename | Cumulative Reward
--------|------|---------------------|-------------|----------------|------------------
1       | 1    | "red key at (3,5)..." | "move fwd" | image_1_1.png | 0.0
1       | 2    | "red key at (2,5)..." | "turn left" | image_1_2.png | 0.0
...
1       | 30   | "goal reached"       | ""         | null          | 1.0
```

### STAGE 3 → Output Format
```
Input to GPT:
[System Prompt Instructions (400 tokens)]
[Full CSV converted to narrative (4500 tokens)]
                    ↓
            Send to GPT-4-turbo
            (temperature=0.2)
                    ↓
Output from GPT:
"The agent demonstrates a systematic approach to finding the key.
In 48/50 episodes, it successfully identifies and picks up the key
within 5 steps. After acquiring the key, it navigates directly to
the door, showing a clear two-phase strategy: search → unlock.
The agent's field of vision (7x7 window) limits exploration to
immediate surroundings, but it compensates by consistently turning
left first to maximize coverage. Average success time: 12.3 steps."

Token usage: 8,124 input + 287 output = 8,411 total
```

---

## Key Questions Answered

### Q1: Do we use LLM during "build experience"?
**NO**. Stage 2 is purely mechanical:
- Collect what agent observes (text via wrapper)
- Record what it does (action from model)
- Save to CSV + PNG files
- **No LLM involved**

The word "build" means "collect/construct data", not "generate".

### Q2: Is there a system prompt?
**YES**, in Stage 3 (`summarize.py` → `create_prompt()`):
- Multiple versions available (8+ variants)
- Each tailored to environment (door-opening, obstacle avoidance, etc.)
- ~400 tokens each
- Instructs GPT on what patterns to analyze
- Example: "Focus on: recurring patterns, decision-making, efficiency in identifying objects..."

### Q3: What exactly gets sent to the LLM?
**Full concatenated trajectory** + **System prompt**:
```
[SYSTEM PROMPT - Instructions on what to analyze]

Episode 1, Step 1: red key at (3,5), blue door at (7,8)
Next Action: move forward

Episode 1, Step 2: red key at (2,5), blue door at (8,8)
Next Action: turn left

[... 1,500+ more steps across 50 episodes ...]

Episode 50, Step 30: goal reached
Next Action:
Episode Ended
```

Total: ~8,000+ tokens sent to GPT

### Q4: How are observations converted to text?
**Text Wrapper** (`MinigridTextObservationWrapperFull`):
1. Takes pixel observation from environment
2. Decodes grid cells: object type, color, position
3. Calculates position relative to agent:
   - "red key 2 tiles to front"
   - "blue door 3 tiles to right"
   - "grey walls surrounding"
4. Returns formatted text

### Q5: What's the role of images?
- Saved as PNG during Stage 2
- Stored alongside CSV
- **Not sent to GPT** (GPT-4-turbo is text-only)
- Used for:
  - Visual verification of trajectory
  - Human inspection
  - Future multi-modal analysis (GPT-4V, etc.)

### Q6: Can we re-summarize without re-running the agent?
**YES**:
1. Run Stage 1 (once) → collect performance metrics
2. Run Stage 2 (once) → collect experience_steps.csv
3. Run Stage 3 (multiple times with different prompts) → different summaries

Stage 2 output (CSV) can be re-analyzed with different system prompts.

---

## File Organization

```
trained_agent_minigrid/
└── run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v/
    ├── config.yaml                          # Environment config
    ├── best_model/
    │   └── best_model.zip                   # Trained PPO model
    ├── vec_normalize.pkl                    # (Optional) normalization
    ├── eval_videos/                         # (Optional) Stage 1 output
    │   └── eval_video_*.mp4
    └── experiences/
        └── experience-20241201_203246-ep_50-mode_optimal/
            ├── experience_steps.csv         # ← STAGE 2 OUTPUT (trajectory log)
            ├── experience_summaries.csv     # ← STAGE 3 OUTPUT (GPT analysis + tokens)
            ├── image_episode_1_step_1.png
            ├── image_episode_1_step_2.png
            ├── ...
            └── image_episode_50_step_50.png
```

---

## Command Reference

### Stage 1: Inference
```powershell
python -m minigrid_local.eval `
  --best-model-path "path/to/best_model" `
  --num-episodes 500 `
  --max-steps 70
```

### Stage 2: Build Experience
```powershell
python -m minigrid_local.build_experience `
  --run-path "path/to/run" `
  --num-episodes 50 `
  --max-steps 50 `
  --mode optimal
```

Mode options: `optimal`, `random`, `partially_random_0.2`, `pattern`

### Stage 3: Summarize
```powershell
python -m shared.summarize `
  --run-path "path/to/run"
  # (automatically finds latest experience_id)
```

Or explicit:
```powershell
python -m shared.summarize `
  --run-path "path/to/run" `
  --experience-id "experience-20241201_203246-ep_50-mode_optimal"
```

---

## Crafter Pipeline (Similar Architecture)

MiniGrid pipeline described above applies to Crafter too:

### Crafter Stage 1: Inference
```powershell
python -m crafter_local.eval --best-model-path <path> --num-episodes 500
```

### Crafter Stage 2: Record Experience
```powershell
python -m crafter_local.record --run-path <path>
```

### Crafter Stage 3: Summarize
```powershell
python -m crafter_local.summarize_experience --exp-dir "experience_dir/<name>"
```

Crafter has more complex observations (inventory, achievements, etc.) but same 3-stage flow.

---

## Text Observation Examples

### Example 1: Simple Door Room
```
Environment state:
  [Agent] → [empty] → [Key] → [Door]

Text representation:
"red key 2 tiles in front of, blue door (opened) 3 tiles in front of, grey walls surrounding"
```

### Example 2: L-Shaped Path
```
Environment state:
       [Door]
         ↑
       [empty]
         ↑
  [empty] ← [Agent]

Text representation:
"blue door 2 tiles in front-left area, grey walls at [(0,0), (0,1), ...], path clear to the left"
```

---

## Action Translation

Actions available: `forward`, `left`, `right`, `pickup`, `toggle`, `drop`

When saved to CSV:
```
Action Index 0 → "move forward"
Action Index 1 → "turn left"
Action Index 2 → "turn right"
Action Index 3 → "pick up"
Action Index 4 → "toggle"
Action Index 5 → "drop"
```

---

## System Prompt Versions (summarize.py)

All in `create_prompt()` function:

| Version | Environment | Focus |
|---------|-------------|-------|
| `policy_prompt` | Generic doors | Basic strategy |
| `policy_prompt_2` | Generic doors | More detailed |
| `policy_prompt_3` | Generic doors | Quantitative metrics |
| `policy_prompt_4` | Red/blue doors | Two-door sequence |
| `policy_prompt_red_blue` | Red/blue doors | Door order preference |
| `policy_prompt_lava_gap` | Obstacle course | Navigation around hazards |
| `policy_prompt_dynamic_obstacles` | Moving obstacles | Collision avoidance |
| `policy_prompt_simple_crossing` | Crossing task | Path finding |
| Crafter variants | Complex world | Achievement tracking |

Select prompt by editing `summarize.py` `create_prompt()` return statement.

---

## Key Insights

1. **Three-stage design** separates concerns:
   - Stage 1: Agent performance
   - Stage 2: Trajectory logging
   - Stage 3: Policy interpretation

2. **Text wrapper is critical**:
   - Makes observations LLM-digestible
   - Encodes position relativity
   - Field-of-view aware

3. **Full trajectory needed**:
   - Single episodes won't reveal patterns
   - 50 episodes × 30 steps = 1,500+ data points
   - GPT analyzes across all to find recurring behaviors

4. **System prompt drives analysis**:
   - Different prompts → different insights
   - Can re-summarize same trajectory multiple ways
   - Temperature=0.2 keeps analysis consistent

5. **Cost-efficient LLM use**:
   - ~8,000 tokens input (trajectory)
   - ~250 tokens output (summary)
   - ~$0.10 per summarization (GPT-4-turbo)
   - Cost justified by rich behavioral analysis

---

## Troubleshooting Checklist

- [ ] OPENAI_API_KEY set? Check: `$env:OPENAI_API_KEY` or `.env` file
- [ ] experience_steps.csv exists? Should be at `run/experiences/experience-.../`
- [ ] Text observations non-empty? Check CSV "Textual Observation" column
- [ ] Reward column populated? Should have cumulative reward per step
- [ ] Images saved? Should have 50 PNGs (if 50 episodes)
- [ ] GPT response received? Check for API errors in console
- [ ] Summary too short? May be truncated - check token limit in prompt
- [ ] All zeros in reward? Agent may not be reaching goal - check success rate in Stage 1

