
import ast
import operator

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool


# --------------------------------
# 1. Connect CrewAI to local Qwen
# --------------------------------

local_llm = LLM(
    model="qwen2.5-coder:1.5b",
    custom_openai=True,
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2
)


# --------------------------------
# 2. Create a safe calculator tool
# --------------------------------

@tool("Basic Calculator")
def basic_calculator(expression: str) -> str:
    """
    Calculate a basic arithmetic expression.
    Supports addition, subtraction, multiplication,
    division, powers, and parentheses.
    """

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def calculate(node):

        if isinstance(node, ast.Expression):
            return calculate(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return node.value
            raise ValueError("Only numbers are allowed.")

        if isinstance(node, ast.BinOp):
            operation = operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operation.")

            left = calculate(node.left)
            right = calculate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Power is too large.")

            return operation(left, right)

        if isinstance(node, ast.UnaryOp):
            value = calculate(node.operand)

            if isinstance(node.op, ast.USub):
                return -value

            if isinstance(node.op, ast.UAdd):
                return value

        raise ValueError("Invalid mathematical expression.")

    try:
        if len(expression) > 100:
            return "Expression is too long."

        tree = ast.parse(expression, mode="eval")
        result = calculate(tree)

        return str(result)

    except Exception as error:
        return f"Calculator error: {error}"


# --------------------------------
# 3. Create the Researcher Agent
# --------------------------------

researcher = Agent(
    role="Study Researcher",
    goal="Analyze the given topic and identify its important concepts.",
    backstory=(
        "You are a patient researcher who breaks complicated "
        "topics into accurate, understandable information."
    ),
    llm=local_llm,
    tools=[basic_calculator],
    allow_delegation=False,
    verbose=False
)


# --------------------------------
# 4. Create the Tutor Agent
# --------------------------------

tutor = Agent(
    role="Friendly Study Tutor",
    goal="Teach the topic clearly using simple language and examples.",
    backstory=(
        "You are an experienced teacher who helps beginners "
        "understand difficult subjects."
    ),
    llm=local_llm,
    allow_delegation=False,
    verbose=False
)


# --------------------------------
# 5. Create the Research Task
# --------------------------------

research_task = Task(
    description=(
        "Analyze this study topic: {topic}. "
        "Identify the main concepts, important facts, "
        "and useful examples. Use the calculator tool "
        "if an arithmetic calculation is needed."
    ),
    expected_output=(
        "A clear research summary with important concepts "
        "and examples."
    ),
    agent=researcher
)


# --------------------------------
# 6. Create the Teaching Task
# --------------------------------

teaching_task = Task(
    description=(
        "Using the research provided, teach the topic: {topic}. "
        "Explain it for a beginner. Include headings, examples, "
        "and a short summary. Avoid unnecessary complexity."
    ),
    expected_output=(
        "A beginner-friendly lesson with explanations, "
        "examples, and a summary."
    ),
    agent=tutor,
    context=[research_task]
)


# --------------------------------
# 7. Assemble the Crew
# --------------------------------

study_crew = Crew(
    agents=[researcher, tutor],
    tasks=[research_task, teaching_task],
    process=Process.sequential,
    verbose=False
)


# --------------------------------
# 8. Function used by Streamlit
# --------------------------------

def run_study_crew(topic: str) -> str:

    result = study_crew.kickoff(
        inputs={"topic": topic}
    )

    return result.raw if hasattr(result, "raw") else str(result)


# --------------------------------
# 9. Test this file directly
# --------------------------------

if __name__ == "__main__":

    answer = run_study_crew(
        "Explain artificial intelligence"
    )

    print("\n===== STUDY ASSISTANT ANSWER =====\n")
    print(answer)
