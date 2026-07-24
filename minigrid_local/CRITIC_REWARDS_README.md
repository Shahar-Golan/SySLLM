# PPO Critic-Enhanced Experience Builder

## New CSV Columns

The experience builder now extracts PPO critic values to provide step-level signals in sparse reward environments.

### Added Columns

| Column | Description | Use Case |
|--------|-------------|----------|
| **Step Reward** | Actual environment reward at this step (usually 0 except at goal) | Ground truth signal |
| **Cumulative Reward** | Total reward accumulated from episode start through this step | Episode progress tracking |
| **Critic Value Before** | V(s) - Critic's estimate of future discounted return before action | Expected value of current state |
| **Critic Value After** | V(s') - Critic's estimate after action (0 if terminal) | Expected value of next state |
| **Value Change** | V(s') - V(s) - How much the critic thinks the state improved | State improvement indicator |
| **TD Error** | r + γV(s') - V(s) - Temporal difference error | Learning signal / surprise |
| **Discounted Return** | Actual γ-discounted return from this step (calculated backward after episode) | Ground truth for critic validation |

### Key Formulas

```
Value Change = V(s') - V(s)
TD Error = r + γ × V(s') - V(s)
Discounted Return = r_t + γ × r_{t+1} + γ² × r_{t+2} + ...
```

Where γ = 0.99 (from your training config).

### Interpretation

**TD Error** (most useful for captioning):
- **Positive**: Agent made better progress than expected → "Moving toward goal"
- **Negative**: Agent made worse progress than expected → "Setback" or "Obstacle encountered"  
- **Near zero**: Critic prediction was accurate → "Routine step"
- **Large magnitude**: Important transition point

**Critic Value Before**:
- **High (>0.8)**: Agent is close to goal or in promising state
- **Low (<0.3)**: Agent is far from goal or in poor state

### Usage Example

```bash
python -m minigrid_local.build_experience \
    --run-path "trained_agent_minigrid\run-..." \
    --num-episodes 50 \
    --max-steps 50 \
    --mode optimal
```

### Sample Output

```csv
Episode,Step,...,Step Reward,Cumulative Reward,Critic Before,Critic After,Value Change,TD Error,Discounted Return
1,1,...,0.0,0.0,0.811,0.843,0.032,0.024,0.200
1,17,...,0.235,0.235,0.929,0.0,-0.929,-0.694,0.235
1,18,...,0.0,0.235,0.0,0.0,0.0,0.0,0.0
```

**Reading the data**: Even though step 1 has `Step Reward=0`, the positive `TD Error=0.024` and high `Critic Before=0.811` indicate the agent is making progress in a valuable state.
