"""
Fully local PDF Q&A agent.

No Ollama, no API keys, no per-request cost — both the embedding model and the
LLM run directly inside this process and use your GPU if one is available.
"""

import streamlit as st
import fitz  # PyMuPDF
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Config — tweak these to trade off speed / quality / VRAM usage
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # swap for a bigger model if you have more VRAM
CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between consecutive chunks

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Model loading (cached so they only load once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)


@st.cache_resource(show_spinner=False)
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
    )
    return tokenizer, model


# ---------------------------------------------------------------------------
# PDF processing
# ---------------------------------------------------------------------------
def extract_pages(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return [page.get_text() for page in doc]


def chunk_pages(pages):
    chunks = []
    for page_num, page_text in enumerate(pages, start=1):
        text = page_text.strip()
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"text": piece, "page": page_num})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_index(chunks, embedder):
    vectors = embedder.encode(
        [c["text"] for c in chunks], normalize_embeddings=True, convert_to_numpy=True
    )
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(question, embedder, index, chunks, top_k):
    q_vec = embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)
    _, idx = index.search(q_vec, top_k)
    return [chunks[i] for i in idx[0]]


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------
def build_prompt(question, context_chunks):
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in context_chunks)
    return (
        "Answer the question using only the context below. "
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def generate_answer(question, context_chunks, tokenizer, model, max_new_tokens):
    prompt = build_prompt(question, context_chunks)
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0][input_ids.shape[1]:], skip_special_tokens=True
    ).strip()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Local PDF Q&A", page_icon="📄")
st.title("📄 Local PDF Q&A Agent")
st.caption(f"Running fully offline on **{DEVICE.upper()}** — no Ollama, no API keys.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve", 2, 8, 4)
    max_new_tokens = st.slider("Max answer length (tokens)", 100, 600, 300, step=50)
    st.divider()
    st.caption(f"Embedding model: `{EMBED_MODEL_NAME}`")
    st.caption(f"LLM: `{LLM_MODEL_NAME}`")

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded:
    if st.session_state.get("filename") != uploaded.name:
        with st.spinner("Reading and indexing PDF..."):
            embedder = load_embedder()
            pages = extract_pages(uploaded.read())
            chunks = chunk_pages(pages)
            if not chunks:
                st.error(
                    "No extractable text found. This may be a scanned/image-only "
                    "PDF, which needs OCR before it can be indexed (not included here)."
                )
            else:
                st.session_state.chunks = chunks
                st.session_state.index = build_index(chunks, embedder)
                st.session_state.filename = uploaded.name
                st.success(f"Indexed {len(chunks)} chunks from {len(pages)} pages.")

    if st.session_state.get("filename") == uploaded.name:
        question = st.text_input("Ask a question about this PDF:")
        if question:
            embedder = load_embedder()
            tokenizer, model = load_llm()
            with st.spinner("Thinking..."):
                top_chunks = retrieve(
                    question, embedder, st.session_state.index, st.session_state.chunks, top_k
                )
                answer = generate_answer(
                    question, top_chunks, tokenizer, model, max_new_tokens
                )
            st.markdown("### Answer")
            st.write(answer)
            with st.expander("Source passages used"):
                for c in top_chunks:
                    st.markdown(f"**Page {c['page']}**")
                    st.write(c["text"])
else:
    st.info("Upload a PDF to get started.")
