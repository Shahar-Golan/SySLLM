"""Analyze which checkpoint had the best performance."""

import numpy as np

eval_file = "best_model/evaluations.npz"
data = np.load(eval_file, allow_pickle=True)

timesteps = data['timesteps']
results = data['results']  # Shape: (25, 100) - 25 checkpoints, 100 episodes each
ep_lengths = data['ep_lengths']

print("="*70)
print("CHECKPOINT PERFORMANCE ANALYSIS")
print("="*70)
print(f"\n{'Checkpoint':<12} {'Timesteps':<12} {'Mean Reward':<15} {'Std Reward':<15} {'Success %':<12}")
print("-"*70)

for i in range(len(timesteps)):
    mean_reward = np.mean(results[i])
    std_reward = np.std(results[i])
    success_pct = (np.sum(results[i] > 0) / len(results[i])) * 100
    
    marker = ""
    if mean_reward > 0.90:
        marker = " 🏆 BEST"
    elif mean_reward > 0.75:
        marker = " ⭐ GOOD"
    elif mean_reward > 0.50:
        marker = " 👍 OK"
    
    print(f"{i+1:<12} {timesteps[i]:<12} {mean_reward:<15.4f} {std_reward:<15.4f} {success_pct:<12.1f}%{marker}")

# Find best checkpoint
best_idx = np.argmax(np.mean(results, axis=1))
best_steps = timesteps[best_idx]
best_mean = np.mean(results[best_idx])

print("-"*70)
print(f"\n🏆 BEST CHECKPOINT: #{best_idx+1} at {best_steps} timesteps")
print(f"   Mean Reward: {best_mean:.4f}")
print(f"   This is the checkpoint you should use!")
print("\nNote: Your current best_model.zip appears to be from checkpoint #{} (at {} steps)".format(
    np.argmax(results[4:]) + 5 if np.max(results[4:]) > 0 else "unknown", 
    timesteps[np.argmax(np.mean(results[4:], axis=1)) + 4] if np.max(results[4:]) > 0 else "unknown"
))
