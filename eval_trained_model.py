"""
Standalone evaluation script for trained MiniGrid agent.

Usage:
    python eval_trained_model.py

This avoids import conflicts by not importing from local project folders.
"""

import os
import sys
import numpy as np

# Debug: Print Python path to verify correct imports
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

# Try to import the wrapper carefully
try:
    from minigrid.wrappers import FlatObsWrapper
    print("✅ Successfully imported FlatObsWrapper")
except Exception as e:
    print(f"⚠️  Could not import FlatObsWrapper: {e}")
    FlatObsWrapper = None


def main():
    """Evaluate the trained agent."""
    
    # Model paths
    model_zip = "best_model/best_model.zip"
    vec_norm_file = "best_model/vec_normalize.pkl"
    
    # Check if model exists
    if not os.path.exists(model_zip):
        print(f"❌ Model not found at: {model_zip}")
        return
    
    print(f"✅ Found model: {model_zip}")
    
    # Create environment with wrapper if available
    # NOTE: This model was trained on MiniGrid-Dynamic-Obstacles-16x16-v0, so we must use the same environment
    print("🌍 Creating environment...")
    try:
        if FlatObsWrapper is not None:
            print("   Using FlatObsWrapper...")
            env = make_vec_env(
                env_id="MiniGrid-Dynamic-Obstacles-16x16-v0",
                n_envs=1,
                wrapper_class=FlatObsWrapper,
            )
        else:
            print("   Creating environment without wrapper...")
            env = make_vec_env(
                env_id="MiniGrid-Dynamic-Obstacles-16x16-v0",
                n_envs=1,
            )
        print(f"   ✅ Environment created: {env}")
    except Exception as e:
        print(f"❌ Error creating environment: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Load normalization (if it exists)
    if os.path.exists(vec_norm_file):
        print("📊 Loading normalization stats...")
        try:
            env = VecNormalize.load(load_path=vec_norm_file, venv=env)
            env.training = False
        except Exception as e:
            print(f"⚠️  Warning: Could not load normalization: {e}")
    
    # Load model
    print("🤖 Loading trained model...")
    try:
        model = PPO.load(path=model_zip, env=env)
        print(f"✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        env.close()
        return
    
    # Run evaluation
    num_episodes = 5
    print(f"\n📈 Evaluating over {num_episodes} episodes...\n")
    
    obs = env.reset()
    rewards = []
    lengths = []
    
    for episode in range(num_episodes):
        done = False
        ep_reward = 0.0
        ep_length = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            
            # Extract scalar values from vectorized environment (n_envs=1)
            reward_scalar = reward[0] if isinstance(reward, np.ndarray) else reward
            done_scalar = done[0] if isinstance(done, np.ndarray) else done
            
            ep_reward += float(reward_scalar)
            ep_length += 1
            done = done_scalar
        
        rewards.append(ep_reward)
        lengths.append(ep_length)
        status = "✅ SUCCESS" if ep_reward > 0 else "❌ FAILED"
        print(f"Episode {episode + 1}: Reward={ep_reward:6.1f}, Length={ep_length:3d}  {status}")
    
    env.close()
    
    # Print summary statistics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_length = np.mean(lengths)
    std_length = np.std(lengths)
    success_rate = sum(1 for r in rewards if r > 0) / len(rewards)
    
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Mean Reward:      {mean_reward:8.2f} ± {std_reward:6.2f}")
    print(f"Mean Length:      {mean_length:8.1f} ± {std_length:6.1f}")
    print(f"Success Rate:     {success_rate*100:6.1f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
