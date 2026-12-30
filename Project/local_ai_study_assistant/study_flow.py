
from crewai.flow.flow import Flow, start, listen

from study_crew import run_study_crew

from study_memory import (
    save_memory,
    get_recent_memories
)


# --------------------------------
# 1. Define the Study Flow
# --------------------------------

class StudyAssistantFlow(Flow):

    # --------------------------------
    # 2. Start the workflow
    # --------------------------------

    @start()
    def receive_question(self):

        print("Starting Study Assistant Flow...")

        self.state["topic"] = self.state.get(
            "topic", "General Studies"
        )

        self.state["question"] = self.state.get(
            "question", ""
        )

        return self.state["question"]


    # --------------------------------
    # 3. Generate AI answer
    # --------------------------------

    @listen(receive_question)
    def generate_answer(self, question):

        print("Generating answer using CrewAI...")

        recent_memories = get_recent_memories(3)

        memory_context = ""

        for memory in recent_memories:

            memory_context += (
                f"\nPrevious topic: {memory[0]}"
                f"\nPrevious question: {memory[1]}"
                f"\nPrevious answer: {memory[2]}\n"
            )

        prompt = f"""
You are a helpful study assistant.

Previous study history:
{memory_context}

Current question:
{question}

Use the previous study history when it is relevant.
Give a clear beginner-friendly answer.
"""

        answer = run_study_crew(prompt)

        self.state["answer"] = answer

        return answer


    # --------------------------------
    # 4. Save answer to memory
    # --------------------------------

    @listen(generate_answer)
    def remember_answer(self, answer):

        print("Saving study history...")

        save_memory(
            self.state["topic"],
            self.state["question"],
            answer
        )

        return answer


# --------------------------------
# 5. Run the Flow
# --------------------------------

def run_study_flow(question, topic="General Studies"):

    flow = StudyAssistantFlow()

    flow.kickoff(
        inputs={
            "question": question,
            "topic": topic
        }
    )

    return flow.state["answer"]
