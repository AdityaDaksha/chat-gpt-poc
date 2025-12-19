import gradio as gr
import ollama

def chat(message, history):
    messages = [{"role": "user" if i % 2 == 0 else "assistant", 
                 "content": msg} for i, msg in enumerate(sum([[h[0], h[1]] for h in history], []))]
    messages.append({"role": "user", "content": message})
    
    response = ollama.chat(model='llama3.2:3b', messages=messages)
    return response['message']['content']

demo = gr.ChatInterface(
    chat,
    title="Local LLM Chat",
    description="ChatGPT-like interface powered by Llama 3.2 running locally"
)

if __name__ == "__main__":
    print("\n🚀 Starting Local LLM Chat...")
    print("📦 Model: Llama 3.2 (3B parameters)")
    print("💻 Running 100% locally - no internet needed!\n")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
