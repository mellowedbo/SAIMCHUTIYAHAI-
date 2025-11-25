# @title 🚀 PROJECT AETHER v3.0: TITAN EDITION (GPU-Accelerated RAG)
# @markdown ### 🔑 Configuration
# @markdown Enter your Gemini API Key below.
GOOGLE_API_KEY = "PASTE_YOUR_API_KEY_HERE" # @param {type:"string"}
PROJECT_NAME = "Aether_Titan_v3" # @param {type:"string"}

# ==========================================
# 1. SYSTEM INJECTION & OPTIMIZATION
# ==========================================
import os
import sys
import shutil
import warnings
import logging
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Suppress warnings for cleaner UI
warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

# INSTALL DEPENDENCIES (Quietly)
print("⚡ [SYSTEM] Spooling up NVMe Drives & Installing Dependencies...")
!pip install -q -U google-generativeai lancedb gradio pymupdf4llm pymupdf sentence-transformers flashrank torch

import torch
import lancedb
import gradio as gr
import google.generativeai as genai
import pymupdf4llm
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, CrossEncoder
from lancedb.pydantic import LanceModel, Vector
from lancedb.embeddings import get_registry

# HARDWARE ACCELERATION CHECK
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⚡ [HARDWARE] Compute Unit Detected: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU (Slow Mode)'}")

# CONFIGURE PATHS (NVMe SLINGSHOT)
BASE_DIR = Path("/content/aether_runtime")
DB_DIR = BASE_DIR / "lancedb"
DOCS_DIR = BASE_DIR / "documents"
IMG_DIR = BASE_DIR / "citation_images" # For rendered pages
VAULT_DIR = Path(f"/content/drive/MyDrive/{PROJECT_NAME}_Vault")

# Create directories
BASE_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)


# CONFIGURE GEMINI
genai.configure(api_key=GOOGLE_API_KEY)

# ==========================================
# 2. THE NEURAL ENGINE (Embeddings & Reranking)
# ==========================================
print("🧠 [NEURAL] Loading SOTA Models to GPU Memory...")

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class NeuralCore:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)
        self.reranker = CrossEncoder(RERANKER_MODEL_NAME, device=DEVICE)

    def embed(self, texts):
        return self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    def rerank(self, query, docs):
        if not docs: return []
        pairs = [[query, doc['text']] for doc in docs]
        scores = self.reranker.predict(pairs)

        ranked_docs = []
        for i, doc in enumerate(docs):
            doc['rerank_score'] = float(scores[i])
            ranked_docs.append(doc)

        return sorted(ranked_docs, key=lambda x: x['rerank_score'], reverse=True)

neural_core = NeuralCore()

# ==========================================
# 3. DATABASE SCHEMA (LanceDB)
# ==========================================
db = lancedb.connect(DB_DIR)

class DocumentChunk(LanceModel):
    vector: Vector(768)
    text: str
    source: str
    page_num: int
    chunk_id: int

table_name = "knowledge_base"
tbl = db.open_table(table_name) if table_name in db.table_names() else db.create_table(table_name, schema=DocumentChunk, mode="overwrite")

# ==========================================
# 4. THE ASYNC SMART INGESTION REACTOR
# ==========================================
executor = ThreadPoolExecutor(max_workers=os.cpu_count())

def process_single_pdf(file_path_str: str):
    """Synchronous function to process one PDF file."""
    file_path = Path(file_path_str)
    filename = file_path.name

    # 1. Convert to Markdown
    try:
        md_text = pymupdf4llm.to_markdown(str(file_path))
    except Exception as e:
        return f"❌ Error reading {filename}: {e}"

    # 2. Chunking
    pages = md_text.split("-----") # PyMuPDF4LLM separates pages
    data_payload = []
    total_chunks = len(tbl)

    for page_counter, page_content in enumerate(pages, 1):
        if len(page_content.strip()) < 10: continue
        words = page_content.split()
        for i in range(0, len(words), 200):
            chunk_text = " ".join(words[i:i+300])
            if not chunk_text: continue
            data_payload.append({
                "text": chunk_text, "source": filename, "page_num": page_counter, "chunk_id": total_chunks
            })
            total_chunks += 1

    if not data_payload:
        return f"⚠️ No content extracted from {filename}."

    # 3. GPU Embedding
    texts = [d['text'] for d in data_payload]
    vectors = neural_core.embed(texts)

    # 4. Ingest to LanceDB
    items = [{
        "vector": vectors[i], "text": d['text'], "source": d['source'],
        "page_num": d['page_num'], "chunk_id": d['chunk_id']
    } for i, d in enumerate(data_payload)]

    tbl.add(items)
    return f"✅ Indexed {len(items)} chunks from {filename}."

async def process_and_ingest(files, progress=gr.Progress()):
    """Asynchronous ingestion pipeline."""
    if not files:
        return "No files uploaded."

    loop = asyncio.get_event_loop()
    tasks = []

    progress(0, desc="Starting Ingestion...")

    # Copy files to persistent storage first
    copied_files = []
    for file_obj in files:
        temp_path = file_obj.name
        persistent_path = DOCS_DIR / Path(temp_path).name
        shutil.copy2(temp_path, persistent_path)
        copied_files.append(persistent_path)

    # Create a processing task for each file
    for i, file_path in enumerate(copied_files):
        task = loop.run_in_executor(executor, process_single_pdf, str(file_path))
        tasks.append(task)

    status_updates = []
    for i, f in enumerate(asyncio.as_completed(tasks)):
        result = await f
        status_updates.append(result)
        progress(i + 1, total=len(tasks), desc="\n".join(status_updates))

    # Create FTS index after all data is added
    try:
        tbl.create_fts_index("text", replace=True)
    except Exception as e:
        status_updates.append(f" FTS Index creation failed: {e}")

    return "\n".join(status_updates) + f"\n\n🎉 Ingestion Complete! DB Size: {len(tbl)} chunks."

# ==========================================
# 5. THE ORACLE (Retrieval & Generation)
# ==========================================
def retrieve_context(query, top_k=15):
    if len(tbl) == 0: return []
    query_vector = neural_core.embed([query])[0]

    # Vector Search
    vector_results = tbl.search(query_vector).limit(top_k).to_list()

    # Keyword Search (FTS)
    try:
        keyword_results = tbl.search(query, query_type="fts").limit(top_k).to_list()
    except: # FTS index might not be ready
        keyword_results = []

    # Merge Unique
    seen_ids = set()
    merged = []
    for r in vector_results + keyword_results:
        uid = f"{r['source']}_{r['chunk_id']}"
        if uid not in seen_ids:
            seen_ids.add(uid)
            merged.append(r)

    # Rerank
    return neural_core.rerank(query, merged)[:5]

def get_gemini_response(message, history):
    context_docs = retrieve_context(message)

    if not context_docs:
        return "Data not found in knowledge base.", []

    context_str = ""
    for i, doc in enumerate(context_docs):
        context_str += f"[Source ID: {i+1}] (File: {doc['source']}, Page: {doc['page_num']})\n{doc['text']}\n\n"

    system_prompt = f"""You are AETHER, an advanced tactical analyst. Use the provided context to answer the user's question.
    RULES:
    1. Answer ONLY using the provided context. If the answer is missing, state "Data not found in knowledge base."
    2. Cite your sources strictly using the Source ID format [Source ID: X].
    3. Be concise and professional.
    CONTEXT:
    {context_str}
    """

    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content(system_prompt + "\n\nUser Query: " + message)

    return response.text, context_docs

# ==========================================
# 6. VISUALIZATION ENGINE (Render PDF Pages)
# ==========================================
def render_page(pdf_name, page_num):
    if not pdf_name or not page_num:
        return None

    pdf_path = DOCS_DIR / pdf_name
    img_path = IMG_DIR / f"{pdf_path.stem}_page_{page_num}.png"

    try:
        if not pdf_path.exists():
            return None # Or a placeholder image

        doc = fitz.open(pdf_path)
        page = doc.load_page(int(page_num) - 1)  # 0-indexed
        pix = page.get_pixmap(dpi=150)
        pix.save(str(img_path))
        doc.close()
        return str(img_path)
    except Exception as e:
        print(f"Error rendering page {page_num} of {pdf_name}: {e}")
        return None

# ==========================================
# 7. GRADIO INTERFACE (The Cockpit)
# ==========================================
async def chat_pipeline(message, history):
    response_text, sources = get_gemini_response(message, history)

    history.append((message, response_text))

    # Render the top source page
    top_source_img = None
    if sources:
        top_source = sources[0]
        top_source_img = render_page(top_source['source'], top_source['page_num'])

    return history, top_source_img

with gr.Blocks(theme=gr.themes.Soft(primary_hue="cyan"), title="Project AETHER v3.0") as demo:
    gr.Markdown(
        """
        # 🌌 PROJECT AETHER v3.0: TITAN EDITION
        ### GPU-Accelerated RAG // Gemini 1.5 Flash // LanceDB Hybrid Search
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_uploader = gr.File(label="Upload Documents (PDF)", file_count="multiple", type="filepath")
            upload_btn = gr.Button("🚀 Ingest into Neural Core", variant="primary")
            ingest_status = gr.Textbox(label="System Status", lines=10, interactive=False)
            gr.Markdown("---")
            citation_viewer = gr.Image(label="Visual Citation", type="filepath")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Aether Intelligence", height=600)
            msg_box = gr.Textbox(label="Query", placeholder="Enter your question here...")

            async def respond(message, chat_history):
                new_history, citation_img = await chat_pipeline(message, chat_history)
                return new_history, citation_img

            msg_box.submit(respond, [msg_box, chatbot], [chatbot, citation_viewer])
            msg_box.submit(lambda: "", None, msg_box) # Clear textbox on submit

    upload_btn.click(
        fn=process_and_ingest,
        inputs=[file_uploader],
        outputs=[ingest_status]
    )

print("⚡ [SYSTEM] All Systems Nominal. Launching Interface...")
demo.queue().launch(share=True, debug=True)
