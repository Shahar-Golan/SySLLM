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