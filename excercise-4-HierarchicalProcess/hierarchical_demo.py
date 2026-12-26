# - Sequential process: tasks run in the order you define.
# - Hierarchical process: the manager decides how to delegate tasks to agents.



from crewai import Agent, Task, Crew, Process, LLM

# 1. Configure your local Ollama model
local_llm = LLM(
    model="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)

# 2. Create specialist agents

researcher = Agent(
    role="Python Researcher",
    goal="Explain Python topics accurately and simply",
    backstory=(
        "You are a patient Python researcher. "
        "You explain technical concepts using simple examples."
    ),
    llm=local_llm,
    verbose=True
)

writer = Agent(
    role="Technical Writer",
    goal="Create clear beginner-friendly tutorials",
    backstory=(
        "You are an experienced technical writer. "
        "You turn technical information into easy lessons."
    ),
    llm=local_llm,
    verbose=True
)

# 3. Create a task
# Notice: there is NO agent= parameter.
# The manager decides which specialist should handle it.

tutorial_task = Task(
    description=(
        "Create a beginner-friendly tutorial about Python functions. "
        "Explain what a function is, why it is useful, "
        "how to define one, and provide two simple code examples. "
        "Include a short conclusion."
    ),
    expected_output=(
        "A clear Python functions tutorial with explanations, "
        "two working code examples, and a conclusion."
    )
)

# 4. Create a hierarchical crew

crew = Crew(
    agents=[researcher, writer],
    tasks=[tutorial_task],
    process=Process.hierarchical,
    manager_llm=local_llm,
    verbose=True
)

# 5. Start the crew

result = crew.kickoff()

# 6. Display final result

print("\n========== FINAL REPORT ==========\n")
print(result)
