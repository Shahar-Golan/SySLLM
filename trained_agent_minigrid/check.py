import pandas as pd

df = pd.read_csv(r"C:\Users\Shahar Golan\VisualStudioProjects\SySLLM\trained_agent\run-20260616-182001-fbf0xq2v-dummy-fbf0xq2v\experiences\experience-20260617_102606-ep_50-mode_optimal\experience_steps.csv")
print(df.head(10))