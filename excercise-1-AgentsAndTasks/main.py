
from crewai import Agent, Task, Crew, Process, LLM

# 1. Connect to local Qwen model
local_llm = LLM(
    model="qwen2.5-coder:1.5b ",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0.2
)

# 2. Create Researcher Agent
researcher = Agent(
    role="Researcher",
    goal="Understand topics and identify important points",
    backstory=(
        "You are a researcher who explains "
        "technical topics in simple language."
    ),
    llm=local_llm,
    verbose=True,
    allow_delegation=False
)

# 3. Create Writer Agent
writer = Agent(
    role="Technical Writer",
    goal="Create clear and structured reports",
    backstory=(
        "You are a technical writer who converts "
        "research into easy-to-understand reports."
    ),
    llm=local_llm,
    verbose=True,
    allow_delegation=False
)

# 4. Create Research Task
research_task = Task(
    description=(
        "Explain Artificial Intelligence. "
        "Identify its meaning, applications, "
        "advantages and limitations. "
        "Use simple language."
    ),
    expected_output=(
        "A structured list of important points "
        "about Artificial Intelligence."
    ),
    agent=researcher
)

# 5. Create Writing Task
writing_task = Task(
    description=(
        "Using the research provided, write a "
        "short report about Artificial Intelligence. "
        "Include an introduction, applications, "
        "advantages, limitations and conclusion."
    ),
    expected_output=(
        "A well-structured report with headings "
        "and clear explanations."
    ),
    agent=writer,
    context=[research_task]
)

# 6. Create Crew
my_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True
)

# 7. Execute Crew
result = my_crew.kickoff()

print("\n========== FINAL REPORT ==========\n")
print(result)
