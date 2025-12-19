import ollama
import time

prompt = "Explain AI in one sentence."

print("🔬 Exploring LLM Parameters\n")

# Temperature comparison
temps = [0.0, 0.7, 1.5]
for temp in temps:
    print(f"Temperature {temp}:")
    response = ollama.chat(
        model='llama3.2:3b',
        messages=[{'role': 'user', 'content': prompt}],
        options={'temperature': temp}
    )
    print(f"→ {response['message']['content']}\n")

# Speed test
print("⚡ Speed Test:")
start = time.time()
response = ollama.chat(
    model='llama3.2:3b',
    messages=[{'role': 'user', 'content': 'Count from 1 to 10'}]
)
elapsed = time.time() - start
tokens = len(response['message']['content'].split())
print(f"Time: {elapsed:.2f}s")
print(f"Speed: ~{tokens/elapsed:.1f} tokens/sec")
