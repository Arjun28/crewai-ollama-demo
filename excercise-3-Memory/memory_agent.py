
from crewai import Agent, Task, Crew, LLM, Memory

# 1. Configure local LLM
local_llm = LLM(
    model="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)

# 2. Configure persistent memory
memory = Memory(
    llm=local_llm,
    embedder={
        "provider": "ollama",
        "config": {
            "model_name": "mxbai-embed-large:latest",
            "url": "http://localhost:11434/api/embeddings"
        }
    },
    storage="./crew_memory"
)

# 3. Create AI agent
assistant = Agent(
    role="Personal Learning Assistant",
    goal="Help the user learn programming",
    backstory=(
        "You are a helpful programming teacher. "
        "Use remembered information to personalize "
        "your explanations."
    ),
    llm=local_llm,
    verbose=True
)

# 4. Create task
task = Task(
    description=(
        "Explain Python functions to the user. "
        "Use any relevant information from memory. "
        "Give a simple explanation and a practical example."
    ),
    expected_output=(
        "A beginner-friendly explanation of Python functions."
    ),
    agent=assistant
)

# 5. Create Crew with memory
crew = Crew(
    agents=[assistant],
    tasks=[task],
    memory=memory,
    verbose=True
)

# 6. Execute
result = crew.kickoff()

print("\n===== FINAL ANSWER =====")
print(result)
