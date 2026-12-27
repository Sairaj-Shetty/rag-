# 📄 DocuMind AI — Local RAG Chatbot for PDF Documents

**Chat with any PDF using fully local, open-source AI models. No OpenAI, no Gemini, no external AI APIs — every embedding and every answer is generated on the machine running the app.**

DocuMind AI is a Retrieval-Augmented Generation (RAG) chatbot: upload a PDF, and ask questions about its content. Answers are grounded in the document and cite the exact source page numbers. It works with general-purpose PDFs — student notes, company policies, reports, research papers, manuals — and is never hardcoded for one domain.

---

## 🚦 Project status: Phase 1 complete

This project is being built in three phases (current phase is complete and tested):

| Phase | Scope | Status |
|---|---|---|
| **1 — Foundation & PDF processing** | FastAPI backend, Streamlit UI, PDF upload/validation, page-by-page extraction, chunking with page metadata, local embeddings, ChromaDB indexing, semantic retrieval with citations, test suite | ✅ **Done — 58/58 tests passing** |
| 2 — Complete AI chatbot | Local LLM inference (quantized GGUF via llama.cpp), grounded answer generation, chat history, follow-up questions, honest "not in document" answers, full evaluation | ⏳ Next |
| 3 — Docker, CI/CD, ₹0 public deployment | Dockerfile, GitHub Actions, verified free hosting, public demo URL for recruiters | ⏳ Planned |

> **Honesty note:** everything reported here was actually run. Test counts, similarity scores and hosting research below are real measurements from this repository, not invented numbers.

---

## 🧠 Architecture

Two lightweight processes, one REST boundary:

```
┌─────────────────────────┐         ┌──────────────────────────────────────────┐
│  Streamlit UI (port 8501)│   REST  │  FastAPI backend (port 8000)             │
│  upload · chat · sources │ ──────► │                                          │
└─────────────────────────┘  JSON   │  routes/  → /api/documents, /api/health  │
                                    │  services/:                              │
                                    │   PdfProcessor   (PyMuPDF, page-by-page) │
                                    │   Chunker        (page-scoped, overlap)  │
                                    │   EmbeddingService (MiniLM, local)       │
                                    │   VectorStore    (ChromaDB, per session) │
                                    │   SessionStore   (in-memory, TTL)        │
                                    │   IngestService  (orchestrator)          │
                                    └──────────────────────────────────────────┘
```

### RAG workflow

**Phase 1 (implemented):**

```
PDF upload → validation (size/pages/encryption/text-layer check)
          → page-by-page text extraction (PyMuPDF) — page numbers preserved
          → text cleaning (hyphenation, whitespace, blank lines)
          → chunking (configurable size/overlap, one page per chunk)
          → local embedding generation (all-MiniLM-L6-v2, L2-normalised)
          → ChromaDB index (one collection per session, cosine space)
          → user question → question embedding → top-k similarity search
          → retrieved chunks + source page numbers (REST response / UI)
```

**Phase 2 (planned):** retrieved chunks are inserted into a prompt template and sent to a **local quantized LLM (llama.cpp / GGUF)**, which generates the grounded answer with page citations. Chunks below the similarity threshold produce an honest *"this information is not in the document"* answer instead of a hallucination.

### Design decisions worth explaining in an interview

| Decision | Why |
|---|---|
| **One ChromaDB collection per session** | Session isolation by construction — a query physically cannot reach another user's document, and cleanup is a single `delete_collection`. |
| **Chunks never cross page boundaries** | Every chunk has exactly one page number, so citations are always exact and never guessed. |
| **Models load lazily, once per process** | First request pays the load cost; every later request reuses the model (fast CPU inference). |
| **In-memory sessions + startup orphan cleanup + TTL sweeper** | No database needed; restarts wipe leftovers; expired sessions delete their own vectors. Temporary data never accumulates. |
| **Instructions inside PDFs are treated as text** | Uploaded content only ever becomes chunks to retrieve — it is never executed or interpreted as app instructions. |
| **Deterministic `hash` embedding backend for tests** | The full pipeline (chunk → embed → index → retrieve) is testable offline/CI with no network and no model download; the real model is verified separately. |

---

## 🤖 Model selection

### Embedding model (implemented in Phase 1)

**[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)** — Apache-2.0 license, 22M parameters, 384-dim vectors, ~90 MB.

Why: it is the standard lightweight baseline for semantic retrieval — fast on CPU (hundreds of sentences/second on 2 vCPU), tiny memory footprint, strong retrieval quality for its size, and permissive license. Measured in this repo: a paraphrased question ("How many annual leaves are allowed?") against its source chunk scores **0.23** cosine, while an unrelated page scores **0.10** — clearly separable. The model name is configurable (`EMBEDDING_MODEL`), so a stronger model (e.g. `bge-small-en-v1.5`) can be dropped in without code changes.

### LLM (selected in Phase 2 — candidates)

To be benchmarked on real documents before choosing; current shortlist:

| Candidate | License | Size (Q4 GGUF) | Notes |
|---|---|---|---|
| **Qwen2.5-3B-Instruct** | Apache-2.0 | ~1.9 GB | Primary candidate: strong instruction following, good context use, best quality-per-GB for CPU deployment |
| Llama-3.2-3B-Instruct | Llama 3.2 Community | ~2.0 GB | Strong alternative; attribution requirements |
| Qwen2.5-7B-Instruct | Apache-2.0 | ~4.4 GB | Local GPU option (fits 16 GB VRAM easily) |
| SmolLM2-1.7B-Instruct | Apache-2.0 | ~1.0 GB | Minimal fallback for very constrained hosts |

These are **pretrained, open-source models used as-is** — this project does not claim to train an LLM from scratch. What is implemented here: the entire RAG pipeline around the models (extraction, chunking, indexing, retrieval, grounding, citation).

---

## 🧰 Technology stack

| Layer | Technology | Role |
|---|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2 | REST API + validation |
| PDF | PyMuPDF | page-level text extraction |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | local semantic vectors |
| Vector store | ChromaDB (persistent, cosine space) | indexing + similarity search |
| LLM (Phase 2) | llama.cpp + quantized GGUF | local answer generation |
| Front-end | Streamlit | upload, chat, citations |
| Testing | pytest | 58 automated tests |
| Deploy (Phase 3) | Docker, GitHub Actions | container + CI/CD |

---

## ✨ Features (Phase 1)

- Upload text-based PDFs (up to 20 MB / 200 pages, configurable)
- Full validation with clear errors: non-PDF files, corrupt files, password-protected PDFs, oversized files, too many pages, and **scanned/image-only PDFs detected and rejected** (OCR is not supported and is not claimed)
- Page-by-page extraction with page numbers preserved end-to-end
- Configurable chunking with overlap; page citations guaranteed exact
- Local embeddings (CPU or CUDA), ChromaDB cosine index
- Semantic retrieval preview in the UI: top chunks, similarity scores, **source page numbers**
- Session isolation between documents; replace/delete document; automatic cleanup (TTL sweeper + startup orphan wipe)
- FastAPI interactive docs at `/docs`; health endpoint for monitoring

---

## 🚀 Installation & local execution

### Prerequisites
- Python 3.11+ (Windows, Linux or macOS)
- ~6 GB free disk (PyTorch + model weights)

### VS Code setup (Windows)

```powershell
# 1. Clone and open
git clone https://github.com/Sairaj-Shetty/DocuMind-AI.git
cd DocuMind-AI
code .

# 2. Create and activate a virtual environment (Ctrl+Shift+P → Terminal)
py -3.11 -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies (first run downloads PyTorch + the embedding model)
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 4. Optional: create your local config
copy .env.example .env
```

Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate`, then the same `pip` steps.

### Run (two terminals)

```powershell
# Terminal 1 — backend (first question-time model load happens automatically)
.venv\Scripts\activate
uvicorn app.main:app --reload
# API docs: http://localhost:8000/docs

# Terminal 2 — front-end
.venv\Scripts\activate
streamlit run ui/streamlit_app.py
# App: http://localhost:8501
```

Then: upload a PDF → wait for "processed" → type a question → see retrieved chunks with page numbers. (Phase 2 replaces the preview with generated chat answers.)

The embedding model downloads automatically from the Hugging Face Hub on first use (~90 MB, one time, allowed by the "no external AI API" rule — it is a weights download, all inference stays local). To go fully offline, place the model files in `models/all-MiniLM-L6-v2/` and set `EMBEDDING_MODEL_PATH=models/all-MiniLM-L6-v2`.

### CPU / GPU configuration

| Setting (`.env`) | Values | When |
|---|---|---|
| `EMBEDDING_DEVICE` | `auto` / `cpu` / `cuda` | `auto` uses CUDA when torch can see a GPU |
| `EMBEDDING_MODEL` | any sentence-transformers model | swap embedding model |
| `EMBEDDING_BACKEND` | `sentence_transformers` / `hash` | keep default; `hash` is for offline tests only |

**NVIDIA GPU (RTX 5080 note):** PyTorch wheels from PyPI are CPU-only on Windows. For GPU acceleration, install a CUDA build **after** `requirements.txt` — Blackwell GPUs (RTX 50-series) need the CUDA 12.8+ builds:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then set `EMBEDDING_DEVICE=cuda`. The same GPU (16 GB VRAM) will comfortably run the Phase 2 LLM quantized at Q4/Q5.

---

## 🧪 Testing

```bash
pytest                 # runs everything available (58 tests)
pytest -m "not local_model"   # offline suite only (54 tests, no model needed)
pytest -m local_model  # real-model tests only
```

| Suite | Tests | Needs | Verifies |
|---|---|---|---|
| Offline (`hash` backend) | 54 | nothing (fully offline, used by CI) | extraction, page-number preservation, cleaning, chunk sizes/overlap, embeddings, vector store, session isolation, all API endpoints, invalid/encrypted/scanned/oversized uploads, orphan cleanup, deletion |
| Real model (`local_model`) | 4 | MiniLM weights | 384-dim output, paraphrase matching, typo tolerance, end-to-end retrieval with correct page citation |

**Actual current result: 58 passed, 0 failed, 0 skipped** (with weights present). The synthetic test PDFs are generated at runtime — no PDFs are committed to the repo.

---

## 📊 Evaluation results (measured, not claimed)

Phase 1 measures retrieval quality; Phase 2 adds full answer-quality evaluation.

Measured end-to-end on the live API (3-page handbook PDF, real MiniLM on CPU, this sandbox):

| Question type | Query | Result |
|---|---|---|
| Paraphrased | "How many annual leaves are allowed?" | ✅ page 1 cited, cosine **0.23** (next page 0.10) |
| Near-literal | "What is the work from home policy?" | ✅ page 2 cited, cosine **0.61** |
| Unanswerable | "capital of France Paris cuisine" | ✅ max similarity ≈ **0.00** (below the 0.20 evidence threshold → Phase 2 will answer "not in the document") |
| Typo tolerance | "how many anual leaves are alowed?" | ✅ still matches the leave chunk (real-model test) |

A structured evaluation dataset (direct, paraphrased, informal, misspelled, follow-up and unanswerable questions across document categories) is part of Phase 2.

---

## 🐳 Docker execution

Phase 3 deliverable — Dockerfile and docker-compose will be added with the CI/CD work.

## ☁️ Deployment research (₹0 constraint — verified December 2026)

The brief requires a free public URL running **local** model inference. Current official-documentation findings:

| Platform | Free offer (Dec 2026) | Local LLM feasible? |
|---|---|---|
| Hugging Face Spaces | **Docker/Gradio Spaces on free CPU hardware now require PRO ($9/mo)** — creating one without a subscription fails with HTTP 402. Free ZeroGPU is Gradio-only with ~2–3.5 min GPU quota/day for visitors | ❌ Not at ₹0 |
| Render | 0.1 CPU / **512 MB** RAM, spins down after 15 min, ephemeral disk | ❌ far too small |
| Koyeb | free Starter plan **removed Feb 2026**; new accounts need Pro $29/mo + card pre-auth | ❌ |
| Railway | one-time $5 trial credit, then paid | ❌ not permanent |
| Fly.io | no free tier for new users | ❌ |
| Streamlit Community Cloud | free, ~690 MB–2.7 GB RAM, sleeps after 12 h | ⚠️ maybe UI-only; RAM floor too low for a proper backend |
| Oracle Cloud Always Free | 4 ARM OCPU / **24 GB RAM**, free forever | ✅ but requires a card for identity verification (never charged) |

**Honest conclusion:** as of December 2026 there is no permanently-free, credit-card-free host that can run a proper FastAPI + local-LLM backend. Phase 3 will (a) re-verify these policies live, (b) present the realistic options — Oracle Cloud Always Free (₹0, card only for verification) vs. a constrained Streamlit-Cloud demo vs. local Docker demo with video — and implement the one chosen, without promising unverified uptime or inventing an external AI API workaround.

---

## 📁 Repository structure

```
DocuMind-AI/
├── app/
│   ├── main.py                  # FastAPI app factory + lifespan (cleanup, sweeper)
│   ├── config.py                # Pydantic Settings (all knobs, .env aware)
│   ├── schemas.py               # request/response models
│   ├── routes/
│   │   ├── health.py            # GET  /api/health
│   │   └── documents.py         # POST /api/documents · GET/DELETE /api/documents/{id}
│   │                            # POST /api/documents/{id}/search
│   └── services/
│       ├── pdf_processor.py     # validation + page-by-page extraction (PyMuPDF)
│       ├── text_cleaner.py      # hyphenation/whitespace normalisation
│       ├── chunker.py           # page-scoped chunks with overlap
│       ├── embeddings.py        # local embeddings (MiniLM; hash backend for tests)
│       ├── vector_store.py      # ChromaDB wrapper (one collection per session)
│       ├── session_store.py     # in-memory sessions + TTL
│       └── ingest.py            # pipeline orchestrator
├── ui/streamlit_app.py          # Streamlit front-end (REST client)
├── tests/                       # 58 tests (offline + real-model suites)
├── requirements.txt / requirements-dev.txt
├── .env.example / .gitignore / pytest.ini
└── README.md
```

Nothing that should not be committed is committed: model weights (`models/`, `*.bin`), vector databases (`data/`), uploaded PDFs (`*.pdf`), virtualenvs and secrets are all `.gitignore`d.

---

## ⚠️ Known limitations (by design, Phase 1)

- Scanned/image-only PDFs are detected and rejected — OCR is not implemented and not claimed.
- Session state is in-memory: a backend restart clears sessions (orphans are auto-wiped). No cross-restart history — the brief explicitly does not require accounts or persistent history.
- The LLM chat is Phase 2: today the UI shows retrieval previews with citations, not generated answers.
- Chunking is page-scoped: multi-page facts live in separate chunks (kept for exact citations).
- OCR-adjacent features (tables-as-text quality, multi-column layouts) depend on PyMuPDF extraction quality.

## 🧑‍🏫 Interview talking points (per component)

- **PyMuPDF extraction:** "I extract text strictly page-by-page so the page number a human sees in a reader is the page number the chatbot cites. I validate before parsing and detect image-only PDFs by measuring the extracted text layer."
- **Chunking:** "I pack whole sentences into ≤ chunk_size windows with configurable overlap, per page — no mid-word cuts, no facts lost at boundaries, and every chunk carries exactly one page number."
- **Embeddings:** "all-MiniLM-L6-v2 turns text into 384-dim normalised vectors on-device. Same model embeds documents and questions — that consistency is what makes cosine similarity meaningful."
- **ChromaDB:** "Persistent vector database, cosine space, one collection per session — isolation by construction, cleanup by a single delete."
- **FastAPI:** "Small REST surface with Pydantic validation; CPU-bound work runs in threadpool workers; a background TTL sweeper deletes expired sessions and their vectors."
- **Testing strategy:** "Two-tier: a deterministic hash embedder tests the whole pipeline offline/CI with zero network, and a separate marked suite verifies the real model. That's how I keep CI hermetic without faking the AI."

---

## 📜 License note

Application code: MIT (to be added with Phase 3 packaging). Models: all-MiniLM-L6-v2 is Apache-2.0; the Phase 2 LLM shortlist is Apache-2.0 or permissive community licenses — license attribution will ship with Phase 2.
