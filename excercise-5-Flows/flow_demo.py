# A Flow is a sequence of Python methods connected together using events and shared state.

# For example, imagine building a Python learning assistant:
# 1. Receive a topic from the user.
# 2. Check whether the topic is valid.
# 3. Run an AI Crew to explain it.
# 4. Save the generated lesson.
# 5. Display the result.


# Flow	- Defines the workflow
# @start()	- Marks the starting method
# @listen()	- Runs a method after another method completes
# @router()	- Chooses the next path based on a condition
# state	- Stores information shared across workflow steps
# @persist	- Enables persistence of Flow state
# and_()	Wait for multiple steps
# or_()	Continue when any one step completes


from crewai import Agent, Task, Crew, Process, LLM
from crewai.flow import Flow, start, listen

# 1. Configure local Ollama Qwen model
local_llm = LLM(
    model="qwen2.5-coder:1.5b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)


# 2. Create the Flow
class LearningFlow(Flow):

    @start()
    def get_topic(self):
        print("\nSTEP 1: Getting learning topic")

        # Example topic
        self.state["topic"] = "Python functions"

        print("Topic:", self.state["topic"])

        return self.state["topic"]


    @listen(get_topic) # prev step - start
    def generate_lesson(self, topic): # current step
        print("\nSTEP 2: Generating lesson with Qwen")

        # Create an AI agent
        teacher = Agent(
            role="Python Teacher",
            goal="Explain Python topics to beginners",
            backstory=(
                "You are a patient Python teacher. "
                "You use simple explanations and examples."
            ),
            llm=local_llm,
            verbose=True
        )

        # Create a task
        lesson_task = Task(
            description=(
                f"Explain {topic} to a Python beginner. "
                "Include a simple explanation, two code examples, "
                "and a short conclusion."
            ),
            expected_output="A beginner-friendly Python lesson.",
            agent=teacher
        )

        # Create and run the Crew
        lesson_crew = Crew(
            agents=[teacher],
            tasks=[lesson_task],
            process=Process.sequential,
            verbose=True
        )

        result = lesson_crew.kickoff()

        # Save result in Flow state, Think of it as a shared storage area for your workflow.
        self.state["lesson"] = result.raw # The Flow state stores information that other methods can access.

        return result.raw


    @listen(generate_lesson) # prev step
    def show_result(self, lesson): # current step
        print("\nSTEP 3: Final lesson")
        print("=" * 50)
        print(lesson)
        print("=" * 50)

        return "Learning Flow completed!"


# 3. Run the Flow
if __name__ == "__main__":
    flow = LearningFlow()
    result = flow.kickoff()

    print("\nFlow result:", result)
