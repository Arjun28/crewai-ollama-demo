

from pathlib import Path
from crewai.tools import tool

@tool("File Reader")
def read_file(filename: str) -> str:
    """Read a text file from the project folder.
    Use this tool to retrieve document contents."""

    # Only allow files in the current project folder
    base_dir = Path(__file__).resolve().parent
    file_path = (base_dir / filename).resolve()

    if file_path.parent != base_dir:
        return "Error: Only project-folder files are allowed."

    if not file_path.is_file():
        return "Error: File not found."

    if file_path.suffix.lower() != ".txt":
        return "Error: Only TXT files are supported."

    try:
        return file_path.read_text(encoding="utf-8")
    except OSError as error:
        return f"Error reading file: {error}"
