
from study_memory import (
    save_memory,
    get_recent_memories,
    search_memories
)


# Save an example
save_memory(
    "Python",
    "What is a variable?",
    "A variable stores a value in a program."
)


# Display recent memories
print("\nRECENT STUDY HISTORY")

for memory in get_recent_memories():

    print("\nTopic:", memory[0])
    print("Question:", memory[1])
    print("Answer:", memory[2])


# Search memories
print("\nSEARCH RESULTS")

results = search_memories("Python")

for result in results:
    print(result)
