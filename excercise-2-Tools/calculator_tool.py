
from crewai.tools import tool

@tool("Calculator")
def calculator(expression: str) -> str:
    """Calculate a basic mathematical expression.
    Use this tool for addition, subtraction,
    multiplication and division.
    """

    allowed = set("0123456789+-*/(). ")

    if not expression or not set(expression) <= allowed:
        return "Error: Invalid mathematical expression"

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception:
        return "Error: Could not calculate expression"
