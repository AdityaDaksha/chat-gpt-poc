import gradio as gr
import ollama
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime

# Global state
embeddings = OllamaEmbeddings(model="llama3.2:3b")
vectorstore = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")
docs_metadata = []

def add_document(file):
    """Add document to collection"""
    if file is None:
        return "❌ No file uploaded"
    
    print(f"\n📄 Adding: {file.name}")
    
    loader = PyPDFLoader(file.name) if file.name.endswith('.pdf') else TextLoader(file.name)
    docs = loader.load()
    
    # Add metadata
    for i, doc in enumerate(docs):
        doc.metadata.update({
            "source": file.name,
            "page": i + 1,
            "upload_date": datetime.now().strftime("%Y-%m-%d"),
            "doc_type": "pdf" if file.name.endswith('.pdf') else "text"
        })
    
    print(f"✓ Loaded {len(docs)} pages")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"✓ Split into {len(chunks)} chunks")
    
    print(f"⏳ Creating embeddings...")
    vectorstore.add_documents(chunks)
    
    docs_metadata.append({
        "name": file.name,
        "chunks": len(chunks),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M")
    })
    
    print(f"✅ Done!\n")
    
    summary = f"✅ Added {file.name}\n\n📚 Total: {len(docs_metadata)} documents\n\n"
    for doc in docs_metadata:
        summary += f"• {doc['name']} ({doc['chunks']} chunks) - {doc['date']}\n"
    
    return summary

def clear_all():
    """Clear all documents"""
    global vectorstore, docs_metadata
    vectorstore.delete_collection()
    vectorstore = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")
    docs_metadata = []
    print("\n🗑️ Cleared all documents\n")
    return "🗑️ All documents cleared"

def get_source_list():
    """Get list of sources for dropdown"""
    if not docs_metadata:
        return ["All"]
    return ["All"] + [doc['name'] for doc in docs_metadata]

def chat_basic(message, history):
    """Basic similarity search"""
    if len(docs_metadata) == 0:
        return "⚠️ Please upload documents first!"
    
    docs = vectorstore.similarity_search(message, k=3)
    context = "\n\n".join([d.page_content for d in docs])
    
    prompt = f"Context:\n{context}\n\nQuestion: {message}\n\nAnswer:"
    response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

def chat_mmr(message, history):
    """MMR search - diverse results"""
    if len(docs_metadata) == 0:
        return "⚠️ Please upload documents first!"
    
    docs = vectorstore.max_marginal_relevance_search(message, k=3, fetch_k=10)
    context = "\n\n".join([d.page_content for d in docs])
    
    prompt = f"Context:\n{context}\n\nQuestion: {message}\n\nAnswer:"
    response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

def chat_filtered(message, source_filter, history):
    """Search with metadata filtering"""
    if len(docs_metadata) == 0:
        return "⚠️ Please upload documents first!"
    
    filter_dict = {}
    if source_filter and source_filter != "All":
        filter_dict["source"] = source_filter
    
    docs = vectorstore.similarity_search(message, k=3, filter=filter_dict if filter_dict else None)
    context = "\n\n".join([d.page_content for d in docs])
    
    prompt = f"Context:\n{context}\n\nQuestion: {message}\n\nAnswer:"
    response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

def chat_citations(message, history):
    """Search with citations"""
    if len(docs_metadata) == 0:
        return "⚠️ Please upload documents first!"
    
    docs = vectorstore.similarity_search(message, k=3)
    
    context_parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', '?')
        context_parts.append(f"[Source {i}: {source}, Page {page}]\n{doc.page_content}")
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""Context from documents:
{context}

Question: {message}

Instructions:
1. Answer based ONLY on the context above
2. Cite sources using [Source X] format
3. If answer not in context, say "I don't know based on provided documents"

Answer:"""
    
    response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

# UI
with gr.Blocks() as demo:
    gr.Markdown("""
    # 📚 Complete RAG System
    **Features:** Multi-doc | 4 Search Methods | Metadata | Citations
    """)
    
    # Document Management
    with gr.Row():
        file_input = gr.File(label="Upload Document (PDF/TXT)")
        add_btn = gr.Button("➕ Add Document", variant="primary")
        clear_btn = gr.Button("🗑️ Clear All", variant="stop")
    
    status = gr.Textbox(label="📊 Document Status", lines=6)
    
    gr.Markdown("---")
    
    # Search Methods
    with gr.Tabs():
        with gr.Tab("🔍 Basic Search"):
            gr.Markdown("""
            **Standard Similarity Search**
            - Fast and simple
            - Returns most similar chunks
            """)
            chat1 = gr.ChatInterface(chat_basic)
        
        with gr.Tab("🎯 MMR Search"):
            gr.Markdown("""
            **Maximal Marginal Relevance**
            - Diverse results
            - Avoids duplicate/similar chunks
            - Better topic coverage
            """)
            chat2 = gr.ChatInterface(chat_mmr)
        
        with gr.Tab("🔎 Filtered Search"):
            gr.Markdown("""
            **Search Specific Documents**
            - Filter by source
            - Great for multi-doc collections
            """)
            source_dropdown = gr.Dropdown(
                choices=["All"], 
                value="All", 
                label="Filter by Source",
                interactive=True
            )
            chat3 = gr.ChatInterface(
                lambda msg, hist: chat_filtered(msg, source_dropdown.value, hist)
            )
        
        with gr.Tab("📝 With Citations"):
            gr.Markdown("""
            **Answer with Sources**
            - Shows source document & page
            - Know where info came from
            - Verifiable answers
            """)
            chat4 = gr.ChatInterface(chat_citations)
    
    # Event handlers
    add_btn.click(add_document, inputs=file_input, outputs=status)
    clear_btn.click(clear_all, outputs=status)
    
    def update_dropdown():
        return gr.Dropdown(choices=get_source_list())
    
    add_btn.click(update_dropdown, outputs=source_dropdown)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("📚 COMPLETE RAG SYSTEM")
    print("="*60)
    print("\n✨ Features:")
    print("  • Multi-document support")
    print("  • 4 search methods (Basic, MMR, Filtered, Citations)")
    print("  • Metadata tracking")
    print("  • Persistent storage")
    print("\n🚀 Starting server...\n")
    demo.launch(server_name="127.0.0.1", server_port=7865, theme=gr.themes.Soft())
