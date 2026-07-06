1. Modify Step 3.2: Include Image Paths in the Trajectory String
Currently, the concatenate_experience(exp_episodes_data) function in shared/summarize.py parses the CSV and builds a narrative string that includes the "Textual Observation" and "Next Action". It currently ignores the "Image Filename" column.  
Action: Edit concatenate_experience to extract the Image Filename from each step's dictionary.
Modification: Append the image reference to the text block for each step. You can also construct the full path here if you have the base directory.
Target Format Example:PlaintextEpisode 1, Step 10: blue ball at (3,5), ...
Next Action: move forward
Image Reference: image_episode_1_step_10.png
2. Modify Step 3.3: create a new system prompt in the create_prompt() function. Now that the LLM is actually receiving the Image Reference strings in the trajectory logs, it can output them. 
Action: Add explicit instructions in the prompt's GENERAL INSTRUCTIONS or OUTPUT SPECIFICATION.
Prompt Suggestion: Tell the LLM: "Whenever you describe a specific behavior, sequence of actions, or pattern (such as the agent going in circles or interacting with an object), you MUST cite the 'Image Reference' paths provided in the trajectory log. Provide the images spanning the behavior (e.g., from the start of the circle to the end)."
3. provide the command that activate the pipeline, but with the parameter that activates the new system promtpt.