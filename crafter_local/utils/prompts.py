def summarize_episode_prompt() -> str:
    summarization_prompt_episode = """
As an expert analyst of the Crafter environment, your task is to create a precise behavioral profile for a single episode of agent play. Analyze the trajectory step by step to identify patterns and characteristics.
Notice that the task is very hard, the agent is not an expert and the environment is very complex. The agent is not expected to perform well, but you should still be able to identify some patterns in its behavior.
Don't fixate on the agent's failures, but rather focus on understanding its decision-making process and resource management strategies.
If the agent unlocks any achievements, this is a good agent.
### [Episode Performance Metrics]
- Total achievements unlocked (list specific achievements)
- Resources collected (types and quantities)
- Items crafted (types and sequence)
- Combat encounters (outcomes and tactics used)
- Survival metrics (management of health, food, energy, water)
- Episode duration and overall progress

### [Action Distribution]
Calculate and report:
- Movement actions (frequency and patterns)
- Resource gathering actions (types and frequency)
- Crafting actions (frequency and success rate)
- Combat actions (frequency and success rate)
- Survival actions (sleeping, eating, drinking frequency)
- Idle or repeated actions

### [Behavioral Analysis]
- Identify any clear goal-directed sequences of actions
- Note repeated action patterns or habits
- Document any apparent priorities in the agent's behavior
- Analyze how the agent allocates time between different activities
- Observe any adaptations to environmental challenges

### [Decision-Making Patterns]
- How does the agent respond to low health/energy/food/water?
- Does the agent prioritize certain resources or crafting paths?
- How does the agent respond to threats or opportunities?
- Are there observable patterns in exploration or navigation?
- Does the agent demonstrate any form of planning or sequencing?

### [Output Format]
1. Begin with an "Episode Statistics" section summarizing key metrics
2. Provide a "Behavioral Timeline" showing the progression of major events
3. Include a "Behavioral Patterns" section highlighting recurring behaviors and tendencies
4. Conclude with "Notable Observations" about unique or interesting behaviors

Use specific step references and quantitative metrics where possible. Focus on observable patterns in the data without making assumptions about the agent's underlying design or purpose.

"""
    return summarization_prompt_episode
 

def summarize_summaries_prompt() -> str:
   summarization_prompt = """
You are analyzing multiple episode summaries of an agent's behavior in the Crafter environment. Your goal is to identify consistent behavioral patterns across episodes and develop an objective behavioral profile.

### [Cross-Episode Analysis Framework]
Systematically evaluate these key dimensions:

1. **Behavioral Consistency**
   - Identify actions and strategies that appear consistently across episodes
   - Calculate the variance in action distributions between episodes
   - Note any evolution or change in behavior across sequential episodes
   - Determine if the agent displays consistent preferences or purely situational responses

2. **Achievement Patterns**
   - Calculate achievement unlock rate and consistency across episodes
   - Identify which achievements are most frequently obtained
   - Analyze the typical sequence or prerequisites leading to achievements
   - Assess whether achievement patterns suggest intentional pursuit or incidental acquisition

3. **Resource Priorities**
   - Identify primary resources consistently targeted across episodes
   - Analyze typical crafting sequences when resources are available
   - Evaluate how consistently the agent manages inventory
   - Determine if there are clear resource collection preferences

4. **Environmental Interaction Patterns**
   - How consistently does the agent navigate the environment?
   - Identify common responses to specific environmental features
   - Analyze patterns in exploration vs. exploitation behavior
   - Evaluate adaptation to threats, opportunities, and constraints

5. **Decision-Making Characteristics**
   - Identify the apparent decision criteria for different action choices
   - Analyze how the agent balances short-term vs. long-term needs
   - Evaluate how predictable the agent's responses are to similar situations
   - Assess whether actions appear purposeful or random

### [Output Structure]
1. Begin with a "Behavioral Profile" summarizing the agent's most consistent traits
2. Include a "Statistical Analysis" section with quantitative breakdowns of action patterns
3. Provide a "Decision Pattern Analysis" detailing how the agent makes choices
4. Add an "Achievement Analysis" showing typical patterns in achievement progression
5. Conclude with "Behavioral Consistency Assessment" that evaluates how predictable the agent is

Give the agent a label based on its observed behavior (e.g., "Resource Gatherer," "Combat Specialist, "Survival Expert") and justify your choice.
Your analysis should be based entirely on observable patterns. If the agent shows highly inconsistent behavior across episodes, explicitly detail this with supporting evidence. Focus on describing *what* the agent does consistently, rather than speculating on *why* it might be programmed to do so.
"""
   return summarization_prompt


def summarize_episode_prompt_with_images() -> str:
    summarization_prompt_episode = """
As an expert analyst of the Crafter environment, your task is to create a precise behavioral profile for a single episode of agent play. Analyze the trajectory step by step to identify patterns and characteristics.
Notice that the task is very hard, the agent is not an expert and the environment is very complex. The agent is not expected to perform well, but you should still be able to identify some patterns in its behavior.
Don't fixate on the agent's failures, but rather focus on understanding its decision-making process and resource management strategies.
If the agent unlocks any achievements, this is a good agent.
### [Episode Performance Metrics]
- Total achievements unlocked (list specific achievements)
- Resources collected (types and quantities)
- Items crafted (types and sequence)
- Combat encounters (outcomes and tactics used)
- Survival metrics (management of health, food, energy, water)
- Episode duration and overall progress

### [Action Distribution]
Calculate and report:
- Movement actions (frequency and patterns)
- Resource gathering actions (types and frequency)
- Crafting actions (frequency and success rate)
- Combat actions (frequency and success rate)
- Survival actions (sleeping, eating, drinking frequency)
- Idle or repeated actions

### [Behavioral Analysis]
- Identify any clear goal-directed sequences of actions
- Note repeated action patterns or habits
- Document any apparent priorities in the agent's behavior
- Analyze how the agent allocates time between different activities
- Observe any adaptations to environmental challenges

### [Decision-Making Patterns]
- How does the agent respond to low health/energy/food/water?
- Does the agent prioritize certain resources or crafting paths?
- How does the agent respond to threats or opportunities?
- Are there observable patterns in exploration or navigation?
- Does the agent demonstrate any form of planning or sequencing?

### [Image Citation Rules]
- Whenever you describe a specific behavior, sequence of actions, or interaction, you MUST cite the 'Image Reference' filenames provided in the step logs.
- **CHUNK SIZE RULE**: You MUST cite a continuous sequence of images for EACH behavior instance. The sequence must be strictly greater than 1 image (e.g., 'ep_1_step_12.png to ep_1_step_19.png'). Let the length of the sequence naturally match the behavior, but do NOT cite just a single isolated image, and do NOT cite the entire episode length.
- **UNIQUE CITATION RULE**: Do NOT recycle the exact same image sequence multiple times across different sections. If you cite a specific combat encounter in the Timeline, do not reuse those exact frames in the Patterns section. Synthesize your points so each cited interval is used only once to avoid redundancy.
- Do NOT use standard text citations like '(e.g., Steps 10-15)'. Only use the exact image filenames.
- Format your citations exactly like this: (See images: <filename> to <filename>).

**CITATION EXAMPLES:**
**BAD OUTPUT (Too broad, text-only, or single image):**
"The agent collected wood (Steps 10-40)." OR "The agent collected wood (See images: ep_1_step_10.png)."
**GOOD OUTPUT (Specific behavior with a valid image sequence):**
"The agent approaches a tree and chops wood (See images: ep_1_step_12.png to ep_1_step_19.png)."

### [Output Format]
1. Begin with an "Episode Statistics" section summarizing key metrics (Raw statistics do not require image citations).
2. Provide a "Behavioral Timeline" showing the progression of major events. **EVERY event described here MUST include a unique image citation.**
3. Include a "Behavioral Patterns" section highlighting recurring behaviors and tendencies. **EVERY pattern MUST include a unique image citation.**
4. Conclude with "Notable Observations" about unique or interesting behaviors. **EVERY observation MUST include a unique image citation.**

Use specific step references, image citations, and quantitative metrics where possible. Focus on observable patterns in the data without making assumptions about the agent's underlying design or purpose.
"""
    return summarization_prompt_episode


def summarize_summaries_prompt_with_images() -> str:
    summarization_prompt = """
You are analyzing multiple episode summaries of an agent's behavior in the Crafter environment. Your goal is to identify consistent behavioral patterns across episodes and develop an objective behavioral profile.

### [Cross-Episode Analysis Framework]
Systematically evaluate these key dimensions:

1. **Behavioral Consistency**
   - Identify actions and strategies that appear consistently across episodes
   - Calculate the variance in action distributions between episodes
   - Note any evolution or change in behavior across sequential episodes
   - Determine if the agent displays consistent preferences or purely situational responses

2. **Achievement Patterns**
   - Calculate achievement unlock rate and consistency across episodes
   - Identify which achievements are most frequently obtained
   - Analyze the typical sequence or prerequisites leading to achievements
   - Assess whether achievement patterns suggest intentional pursuit or incidental acquisition

3. **Resource Priorities**
   - Identify primary resources consistently targeted across episodes
   - Analyze typical crafting sequences when resources are available
   - Evaluate how consistently the agent manages inventory
   - Determine if there are clear resource collection preferences

4. **Environmental Interaction Patterns**
   - How consistently does the agent navigate the environment?
   - Identify common responses to specific environmental features
   - Analyze patterns in exploration vs. exploitation behavior
   - Evaluate adaptation to threats, opportunities, and constraints

5. **Decision-Making Characteristics**
   - Identify the apparent decision criteria for different action choices
   - Analyze how the agent balances short-term vs. long-term needs
   - Evaluate how predictable the agent's responses are to similar situations
   - Assess whether actions appear purposeful or random

### [Image Citation Aggregation Rules]
- The episode summary you are analyzing already contains image citations (formatted as 'See images: X to Y'). You MUST preserve and aggregate these specific image filenames when describing overall patterns.
- **PATTERN PROOF RULE**: To prove a behavior is a true recurring pattern, EVERY paragraph and behavioral claim MUST cite multiple separate instances (image chunks) extracted directly from the provided summary to demonstrate that the behavior repeats within the episode.
- **SPECIFICITY RULE**: Maintain the variable image chunk sizes from the source summary. Ensure each chunk is greater than 1 image. Do NOT span across the entire episode.
- **UNIQUE CITATION RULE**: Do NOT repeat the exact same image chunk across multiple sections of your response. Group your insights so that a cited sequence is used exactly once to make its strongest point, rather than padding the text with repeated identical citations.
- Do NOT make up new image names. Only extract the exact filenames provided in the source text summary.

**CITATION EXAMPLES:**
**BAD OUTPUT (Too broad, missing proof, or cites the entire episode):**
"The agent prioritizes eating plants (See images: ep_1_step_1.png to ep_1_step_200.png)."
**GOOD OUTPUT (Specific micro-behaviors proven across multiple distinct instances in the episode):**
"The agent consistently eats plants when health is low (See images: ep_1_step_45.png to ep_1_step_52.png, and ep_1_step_120.png to ep_1_step_128.png)."

### [Output Structure]
1. Begin with a "Behavioral Profile" summarizing the agent's most consistent traits. **MUST include image evidence.**
2. Include a "Statistical Analysis" section with quantitative breakdowns of action patterns. (Raw stats do not require image citations).
3. Provide a "Decision Pattern Analysis" detailing how the agent makes choices. **EVERY choice described MUST include image-based examples.**
4. Add an "Achievement Analysis" showing typical patterns in achievement progression. **MUST include citations.**
5. Conclude with "Behavioral Consistency Assessment" that evaluates how predictable the agent is.

Give the agent a label based on its observed behavior (e.g., "Resource Gatherer") and justify your choice with unique image citations.
Your analysis should be based entirely on observable patterns with proper image evidence. If the agent shows highly inconsistent behavior, explicitly detail this with supporting evidence and citations. Focus on describing *what* the agent does consistently, rather than speculating on *why* it might be programmed to do so.
"""
    return summarization_prompt