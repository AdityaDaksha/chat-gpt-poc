# Local LLM Chat Application

## Phase 1: Basic LLM Setup

### Setup Instructions

1. **Install Ollama**
   ```bash
   brew install ollama
   ```

2. **Start Ollama service** (in one terminal)
   ```bash
   ollama serve
   ```

3. **Pull the model** (in another terminal)
   ```bash
   ollama pull llama3.2:3b
   ```

4. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the chat app**
   ```bash
   python chat_app.py
   ```

### What You're Learning
- How LLMs run locally
- Model inference and chat completion
- Conversation history management
- Building chat interfaces

---

## Phase 3: Fine-tuning with LoRA

### What is Fine-tuning?
Customize LLM for YOUR specific task by training on YOUR data

### What is LoRA?
- **Low-Rank Adaptation** - Efficient fine-tuning method
- Trains small adapter layers (not entire model)
- **Memory efficient**: 4GB instead of 12GB
- **Fast**: Minutes instead of hours

### Learn Concepts
```bash
python finetune_lora.py
```

### Key Concepts
- **Base Model**: Pre-trained general model
- **Adapter**: Small trainable layers added on top
- **Rank (r)**: Size of adapter (4-64)
- **Merge**: Combine adapter with base model

### Use Cases
- Domain-specific responses (medical, legal)
- Custom writing style
- Task-specific behavior
- Language adaptation

### Requirements for Actual Training
- GPU (or Google Colab free GPU)
- Training data (50-1000+ examples)
- Time (10 min - few hours)

### What You're Learning
- Fine-tuning concepts
- LoRA architecture
- Training workflow
- Adapter merging
- Practical considerations

---

## Phase 2: RAG (Document Q&A)

### What is RAG?
Retrieval Augmented Generation - Ask questions about YOUR documents!

### Run Complete RAG System
```bash
python rag_complete.py
```

### Features
✅ **Multi-document support** - Add multiple docs, search across all
✅ **4 Search Methods:**
  - Basic: Standard similarity search
  - MMR: Diverse results, avoids duplicates
  - Filtered: Search specific documents
  - Citations: Answers with source references
✅ **Metadata tracking** - Source, page, date
✅ **Persistent storage** - Survives restart

### How to Use
1. Open http://127.0.0.1:7860
2. Upload documents (PDF or TXT) - can add multiple!
3. Choose search method (4 tabs)
4. Ask questions!

### Try These Questions (with sample_doc.txt)
- "What are the types of machine learning?"
- "Explain supervised learning"
- "What is overfitting?"
- Compare results across different search methods!

### What You're Learning
- Document loading and chunking
- Text embeddings (vector representations)
- Vector similarity search (4 methods)
- Metadata filtering
- Context injection into prompts
- Citation generation
