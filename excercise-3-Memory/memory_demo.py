
from crewai import Memory, LLM

# 1. Configure Qwen LLM
local_llm = LLM(
    model="qwen2.5-coder:1.5b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    custom_openai=True,
    temperature=0
)

# 2. Configure local Memory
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

# 3. Save user information
memory.remember(
    "The user is learning Python and CrewAI.",
    scope="/user/profile",
    categories=["learning", "preferences"],
    importance=0.9
)

memory.remember(
    "The user prefers simple explanations with practical examples.",
    scope="/user/profile",
    categories=["preferences"],
    importance=0.9
)

# 4. Retrieve information
results = memory.recall(
    "What programming topics is the user learning?",
    scope="/user/profile",
    limit=5,
    depth="shallow"
)

# 5. Display results
print("\n===== RETRIEVED MEMORY =====")

for item in results:
    print(item.record.content)
    print("Score:", item.score)

print("\nMemory saved and retrieved successfully!")


# Run and note the output
# Now close the terminal or stop Python.
# Open memory_demo.py and temporarily comment out the two memory.remember() calls above and Keep the memory.recall() section.:
# If you see the previous information, your persistent memory is working.



# Operation                Python code

# Save information	        "memory.remember(""Some information"")"
# Retrieve information	    "memory.recall(""Your question"")"
# Display memory tree	    print(memory.tree())
# Inspect a scope	        print(memory.info(""/user/profile""))"
# List categories	        print(memory.list_categories())
# Forget a scope	        "memory.forget(scope=""/user/profile"")"
# Reset memory	            memory.reset()