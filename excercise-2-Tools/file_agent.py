
from crewai import Agent, Task, Crew, LLM
from file_tool import read_file

local_llm = LLM(
    model="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0.2
)

# Create file-reading agent
file_agent = Agent(
    role="Document Reader",
    goal="Read documents and explain their contents",
    backstory=(
        "You are an assistant who reads text files "
        "and creates simple summaries."
    ),
    llm=local_llm,
    tools=[read_file],
    verbose=True
)

# Task
task = Task(
    description=(
        "Read the file named sample.txt using "
        "the File Reader tool. Summarize its contents "
        "in five bullet points."
    ),
    expected_output="Five clear summary bullet points.",
    agent=file_agent
)

crew = Crew(
    agents=[file_agent],
    tasks=[task],
    verbose=True
)

result = crew.kickoff()

print("\nDOCUMENT SUMMARY:")
print(result)


# Multiple tools can be added too for example - 

# from crewai import Agent, LLM
# from calculator_tool import calculator
# from file_tool import read_file

# local_llm = LLM(
#     model="qwen2.5:1.5b-instruct",
#     base_url="http://localhost:11434/v1",
#     api_key="ollama",
#     custom_openai=True,
#     temperature=0
# )

# assistant = Agent(
#     role="General AI Assistant",
#     goal="Answer questions using available tools",
#     backstory=(
#         "You can read documents and perform "
#         "mathematical calculations."
#     ),
#     llm=local_llm,
#     tools=[
#         calculator,
#         read_file
#     ],
#     verbose=True
# )