# Imagine a learning assistant that receives a Python topic and decides its difficulty.
# - Beginner topic → Beginner explanation.
# - Advanced topic → Advanced explanation.
# - Unknown topic → Ask the user to choose another topic.

# Why use Literal?
# It tells CrewAI the possible route names. This also helps CrewAI display the branches when you visualize your Flow.


from typing import Literal

from crewai import LLM
from crewai.flow import Flow, start, listen, router


# 1. Connect to local Ollama Qwen
local_llm = LLM(
    model="qwen2.5-coder:1.5b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)


# 2. Create the AI-powered Flow
class AIRouterFlow(Flow):

    # STEP 1: Get topic from user
    @start()
    def get_topic(self):
        print("\nSTEP 1: Receive topic")

        topic = input("Enter a Python topic: ").strip()

        self.state["topic"] = topic

        return topic


    # STEP 2: Ask Qwen to classify the topic
    @listen(get_topic)
    def classify_topic(self, topic):

        print("\nSTEP 2: Qwen is classifying your topic...")

        messages = [
            {
                "role": "system",
                "content": """
You are a Python topic classifier.

Classify the user's topic into exactly ONE category:

beginner:
Basic Python concepts such as variables, loops,
lists, dictionaries, and functions.

advanced:
Advanced Python concepts such as decorators,
generators, asynchronous programming,
multithreading, and metaclasses.

unknown:
Topics that are not Python programming topics,
or topics you cannot confidently classify.

Return ONLY one word:
beginner
advanced
or
unknown

Do not explain your answer.
"""
            },
            {
                "role": "user",
                "content": f"Classify this topic: {topic}"
            }
        ]

        response = local_llm.call(messages=messages)

        raw_result = str(response).strip().lower()

        print("Qwen response:", raw_result)

        # Accept only the three expected categories.
        # If the response is unclear, use the safe fallback.
        first_word = raw_result.split()[0].strip(
            ".,:;\"'`"
        ) if raw_result else ""

        if first_word in ["beginner", "advanced", "unknown"]:
            category = first_word
        else:
            category = "unknown"

        self.state["category"] = category

        print("Detected category:", category)

        return category


    # STEP 3: CrewAI chooses the route
    @router(classify_topic)
    def choose_route(self) -> Literal[
        "beginner", "advanced", "unknown"
    ]:

        category = self.state["category"]

        print("\nSTEP 3: CrewAI routing...")
        print("Selected route:", category)

        return category


    # STEP 4A: Beginner route
    @listen("beginner")
    def beginner_path(self):

        topic = self.state["topic"]

        print("\nBEGINNER LEARNING PATH")
        print("Prepare a simple explanation for:", topic)

        return f"Beginner path selected for: {topic}"


    # STEP 4B: Advanced route
    @listen("advanced")
    def advanced_path(self):

        topic = self.state["topic"]

        print("\nADVANCED LEARNING PATH")
        print("Prepare a technical explanation for:", topic)

        return f"Advanced path selected for: {topic}"


    # STEP 4C: Unknown route
    @listen("unknown")
    def unknown_path(self):

        topic = self.state["topic"]

        print("\nUNKNOWN TOPIC PATH")
        print("Could not classify:", topic)

        return "Please enter a recognizable Python topic."


# 3. Start the Flow
if __name__ == "__main__":

    flow = AIRouterFlow()

    result = flow.kickoff()

    print("\n========== FINAL RESULT ==========")
    print(result)
