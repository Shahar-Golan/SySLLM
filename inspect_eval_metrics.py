"""Inspect training evaluation metrics."""

import numpy as np

eval_file = "best_model/evaluations.npz"
data = np.load(eval_file, allow_pickle=True)

print("Available metrics in evaluations.npz:")
print("-" * 60)
for key in data.files:
    value = data[key]
    if isinstance(value, np.ndarray):
        print(f"\n{key}:")
        print(f"  Shape: {value.shape}")
        print(f"  Type: {value.dtype}")
        if len(value) > 0:
            print(f"  First 5: {value[:5]}")
            print(f"  Last 5: {value[-5:]}")
            if value.dtype in [np.float32, np.float64]:
                print(f"  Mean: {np.mean(value):.4f}")
                print(f"  Max: {np.max(value):.4f}")
                print(f"  Min: {np.min(value):.4f}")
