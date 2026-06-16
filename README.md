# Local PDF Q&A Agent

A small RAG (Retrieval-Augmented Generation) app: upload a PDF, ask questions
about it, get answers. Everything — embeddings and the language model — runs
**inside this Python process on your own GPU**. No Ollama server, no API keys,
no per-request cost.

## How it works

1. **Extract** — PyMuPDF pulls raw text out of the PDF, page by page.
2. **Chunk** — text is split into overlapping ~800-character pieces so the
   model only sees relevant fragments, not the whole document.
3. **Embed** — each chunk is converted to a vector with a small local
   embedding model (`all-MiniLM-L6-v2`).
4. **Retrieve** — when you ask a question, FAISS finds the chunks whose
   vectors are closest to your question's vector.
5. **Answer** — those chunks + your question go into a small open-source
   instruct model (`Qwen2.5-1.5B-Instruct`), loaded directly via Hugging Face
   `transformers` and run on your GPU.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install PyTorch with CUDA support
#    Go to https://pytorch.org/get-started/locally/, pick your CUDA version,
#    and run the command it gives you. Example for CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Install the rest of the dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Your browser will open the app automatically (usually at `http://localhost:8501`).

## First run

The first time you ask a question, the app downloads the embedding model
(~90MB) and the LLM (~3GB) from Hugging Face. This is free and doesn't
require an account or API key — it's just a one-time download, cached at
`~/.cache/huggingface` for every run after that.

## Customizing

All the knobs are at the top of `app.py`:

- `LLM_MODEL_NAME` — swap for a bigger model (e.g. `Qwen/Qwen2.5-7B-Instruct`
  or `microsoft/Phi-3.5-mini-instruct`) if you have more VRAM and want better
  answers, or a smaller one if you're tight on memory.
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — larger chunks give the model more context
  per retrieved piece but reduce precision.
- In the sidebar at runtime: how many chunks get retrieved per question, and
  the max answer length.

### Running a bigger model on a smaller GPU

If you want to try a larger model (7B+) but don't have much VRAM, add 4-bit
quantization:

```bash
pip install bitsandbytes
```

Then in `load_llm()`, pass `load_in_4bit=True` to `from_pretrained(...)`.

## Limitations

- Works on PDFs with selectable/extractable text. Scanned or image-only PDFs
  will index as empty — those need OCR first (e.g. `pytesseract`), which
  isn't included in this version.
- Answers are only as good as what's in the retrieved chunks — this is
  intentional (keeps it grounded in your document rather than the model's
  general knowledge), but it means very vague questions may retrieve the
  wrong passages.
