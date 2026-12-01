# VivekaSutra AI — Grounded Wisdom Mentor

**VivekaSutra AI** is a Retrieval-Augmented Generation (RAG) philosophical and life-guidance mentor grounded in classical Indian scriptures and epics (*Valmiki Ramayana*, *Upanishads*, *Yoga Vasishta*, *Vidur Niti*, *Ashtavakra Gita*, *Sri Rukmini Kalyanam*, and *Stories of Shiva & Parvati*).

## Architecture

1. **Safety & Crisis Classifier (`src/safety`)** — Evaluates user distress and triggers immediate crisis guidance when needed.
2. **Wisdom Relevance Gate (`src/retrieval/wisdom_gate.py`)** — Filters out-of-domain or ambiguous queries before running full retrieval.
3. **Query Analysis (`src/generation/query_analyzer.py`)** — Reformulates user dilemmas into philosophical concepts using Gemini.
4. **Two-Stage Retrieval (`src/retrieval`)** — Dense vector search over **4,941 indexed passages** via FAISS (`sentence-transformers/all-mpnet-base-v2`), followed by cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
5. **Evidence Validation & Synthesis (`src/generation`)** — Verifies passage grounding and synthesizes cited, boundary-aware guidance with Gemini.
6. **Web Interface (`streamlit_app.py` & `src/api.py`)** — Multi-user SQLite authentication, conversation pinning/editing/renaming, and multilingual voice transcription (`en-IN`, `te-IN`, `hi-IN`).

## Quick Start

### 1. Create virtual environment & install dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_api_key
```

### 3. Run the Streamlit Web App
```bash
streamlit run streamlit_app.py --server.port 8501
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

### Optional: Run FastAPI Backend
```bash
uvicorn src.api:app --reload --port 8000
```
