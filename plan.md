1. Block to add to summarize_episode_prompt

### [Image Citation Rules]
- **CRITICAL**: Whenever you describe a specific behavior, sequence of actions, or interaction, you MUST cite the 'Image Reference' filenames provided in the step logs.
- **CHUNK SIZE RULE (CRITICAL)**: You MUST cite a continuous sequence of exactly 2 to 5 images for EACH behavior instance (e.g., 'image_1.png to image_3.png'). Do NOT cite just a single isolated image, and do NOT cite the entire episode length.
- Do NOT use standard text citations like '(e.g., Steps 10-15)'. Only use the exact image filenames.
- Format your citations exactly like this: (See images: <filename> to <filename>).

**CITATION EXAMPLES (CRITICAL):**
❌ **BAD OUTPUT (Too broad, text-only, or single image):**
"The agent collected wood (Steps 10-40)." OR "The agent collected wood (See images: image_episode_1_step_10.png)."
✅ **GOOD OUTPUT (Highly specific micro-behavior with an exact 2-5 image chunk):**
"The agent approaches a tree and chops wood (See images: image_episode_1_step_12.png to image_episode_1_step_15.png)."

2. . Block to add to summarize_summaries_prompt

### [Image Citation Aggregation Rules]
- **CRITICAL**: The episode summaries you are analyzing already contain image citations (formatted as 'See images: X to Y'). You MUST preserve and aggregate these specific image filenames when describing global patterns.
- **PATTERN PROOF RULE (CRITICAL)**: To prove a behavior is a true recurring pattern, EVERY paragraph and behavioral claim MUST cite at least THREE to FOUR separate instances (image chunks) from DIFFERENT episodes, extracted directly from the provided summaries.
- **SPECIFICITY RULE**: Maintain the 2 to 5 image chunk size from the source summaries. Do NOT span across entire episodes.
- Do NOT make up new image names. Only extract the exact filenames provided in the source text summaries.

**CITATION EXAMPLES (CRITICAL):**
❌ **BAD OUTPUT (Too broad, missing proof, or cites only one episode):**
"The agent prioritizes eating plants (See images: image_episode_2_step_1.png to image_episode_2_step_100.png)."
✅ **GOOD OUTPUT (Highly specific micro-behaviors proven across 3 to 4 different episodes):**
"The agent consistently eats plants when health is low (See images: image_episode_2_step_45.png to image_episode_2_step_48.png, image_episode_14_step_22.png to image_episode_14_step_24.png, image_episode_31_step_80.png to image_episode_31_step_83.png, and image_episode_42_step_12.png to image_episode_42_step_15.png)."