
from crewai import Agent, Task, Crew, LLM
from calculator_tool import calculator

# Connect to Ollama
local_llm = LLM(
    model="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)

# Create an agent with calculator tool
math_agent = Agent(
    role="Mathematics Assistant",
    goal="Solve mathematical problems accurately",
    backstory=(
        "You are a mathematics assistant. "
        "Use the Calculator tool for arithmetic."
    ),
    llm=local_llm,
    tools=[calculator],
    verbose=True,
    allow_delegation=False
)

# Create task
math_task = Task(
    description=(
        "Calculate 125 multiplied by 24. "
        "You MUST use the Calculator tool. "
        "Explain the result."
    ),
    expected_output=(
        "The calculation result and a short explanation."
    ),
    agent=math_agent
)

# Create crew
crew = Crew(
    agents=[math_agent],
    tasks=[math_task],
    verbose=True
)

# Run
result = crew.kickoff()

print("\nFINAL ANSWER:")
print(result)
