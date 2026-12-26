# Imagine a learning assistant that receives a Python topic and decides its difficulty.
# - Beginner topic → Beginner explanation.
# - Advanced topic → Advanced explanation.
# - Unknown topic → Ask the user to choose another topic.

# Why use Literal?
# It tells CrewAI the possible route names. This also helps CrewAI display the branches when you visualize your Flow.



from typing import Literal

from crewai import Agent, Task, Crew, Process, LLM
from crewai.flow import Flow, start, listen, router


# ==========================================
# 1. CONNECT TO LOCAL OLLAMA QWEN
# ==========================================

local_llm = LLM(
    model="qwen2.5-coder:1.5b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)


# ==========================================
# 2. CREATE THE FLOW
# ==========================================

class PythonTutorFlow(Flow):

    # STEP 1: Receive topic
    @start()
    def get_topic(self):

        topic = input("\nEnter a Python topic: ").strip()

        self.state["topic"] = topic

        print("\nTopic received:", topic)

        return topic


    # ======================================
    # STEP 2: QWEN CLASSIFIES THE TOPIC
    # ======================================

    @listen(get_topic)
    def classify_topic(self, topic):

        print("\nQwen is classifying the topic...")

        messages = [
            {
                "role": "system",
                "content": """
You are a Python topic classifier.

Choose exactly one category:

beginner:
Variables, loops, lists, dictionaries,
basic functions and basic syntax.

advanced:
Decorators, generators, multithreading,
async programming, metaclasses.

unknown:
Non-Python topics or topics that cannot
be confidently classified.

Return only one word:
beginner, advanced, or unknown.
"""
            },
            {
                "role": "user",
                "content": f"Classify this topic: {topic}"
            }
        ]

        response = local_llm.call(messages=messages)

        raw_result = str(response).strip().lower()

        print("Qwen classification:", raw_result)

        first_word = (
            raw_result.split()[0].strip(".,:;\"'`")
            if raw_result else ""
        )

        if first_word in ["beginner", "advanced", "unknown"]:
            category = first_word
        else:
            category = "unknown"

        self.state["category"] = category

        return category


    # ======================================
    # STEP 3: ROUTE TO THE RIGHT AGENT
    # ======================================

    @router(classify_topic)
    def choose_agent(self) -> Literal[
        "beginner", "advanced", "unknown"
    ]:

        category = self.state["category"]

        print("\nSelected agent branch:", category)

        return category


    # ======================================
    # STEP 4A: BEGINNER AGENT BRANCH
    # ======================================

    @listen("beginner")
    def beginner_agent(self):

        topic = self.state["topic"]

        print("\nStarting Beginner Teacher Agent...")

        beginner_teacher = Agent(
            role="Beginner Python Teacher",
            goal="Teach Python topics in very simple language",
            backstory=(
                "You are a friendly Python teacher. "
                "You teach complete beginners using "
                "small examples and simple explanations."
            ),
            llm=local_llm,
            verbose=True
        )

        beginner_task = Task(
            description=(
                f"Teach the Python topic: {topic}. "
                "Assume the learner is a complete beginner. "
                "Explain the concept simply. "
                "Give two easy Python code examples. "
                "Explain each example and provide a short exercise."
            ),
            expected_output=(
                "A beginner-friendly lesson with explanations, "
                "two code examples and one exercise."
            ),
            agent=beginner_teacher
        )

        beginner_crew = Crew(
            agents=[beginner_teacher],
            tasks=[beginner_task],
            process=Process.sequential,
            verbose=True
        )

        result = beginner_crew.kickoff()

        self.state["lesson"] = result.raw

        print("\n========== BEGINNER LESSON ==========")
        print(result.raw)

        return result.raw


    # ======================================
    # STEP 4B: ADVANCED AGENT BRANCH
    # ======================================

    @listen("advanced")
    def advanced_agent(self):

        topic = self.state["topic"]

        print("\nStarting Advanced Python Teacher Agent...")

        advanced_teacher = Agent(
            role="Advanced Python Expert",
            goal="Explain advanced Python concepts technically",
            backstory=(
                "You are an experienced Python developer. "
                "You explain advanced concepts with "
                "technical details and practical examples."
            ),
            llm=local_llm,
            verbose=True
        )

        advanced_task = Task(
            description=(
                f"Teach the advanced Python topic: {topic}. "
                "Explain how it works internally where relevant. "
                "Give two practical code examples. "
                "Discuss common mistakes and best practices."
            ),
            expected_output=(
                "An advanced technical tutorial with "
                "two code examples and best practices."
            ),
            agent=advanced_teacher
        )

        advanced_crew = Crew(
            agents=[advanced_teacher],
            tasks=[advanced_task],
            process=Process.sequential,
            verbose=True
        )

        result = advanced_crew.kickoff()

        self.state["lesson"] = result.raw

        print("\n========== ADVANCED LESSON ==========")
        print(result.raw)

        return result.raw


    # ======================================
    # STEP 4C: UNKNOWN TOPIC BRANCH
    # ======================================

    @listen("unknown")
    def unknown_agent(self):

        print("\nTopic could not be classified.")
        print("Please enter a recognizable Python topic.")

        self.state["lesson"] = (
            "Unknown topic. Please try another Python topic."
        )

        return self.state["lesson"]


# ==========================================
# 5. RUN THE FLOW
# ==========================================

if __name__ == "__main__":

    flow = PythonTutorFlow()

    flow.kickoff()

    print("\n========== FLOW FINISHED ==========")

    print("Topic:", flow.state["topic"])
    print("Category:", flow.state["category"])

    print("\n========== FINAL LESSON ==========")
    print(flow.state["lesson"])
