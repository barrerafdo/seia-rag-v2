# SEIA RAG V2

Modular multi-agent RAG system for Chilean mining environmental impact assessments (SEIA / RCA), built with LanceDB, OpenAI, and Streamlit.

## Architecture

SEIA RAG V2 separates data infrastructure, retrieval, and agent orchestration into dedicated modules:

- **Data & Infrastructure (`core/db_manager.py`, `scripts/optimize_lancedb.py`)**
  - Thread-safe LanceDB bootstrap (`ensure_lancedb_ready`, `open_seia_table`) that downloads `lancedb_data.zip` from `barrerafdo/seia-lancedb-dataset` onto app disk when `data/lancedb_data/seia_chunks.lance` is absent, extracts it, deletes the zip immediately, and cleans up temporary directories.
  - Offline/maintenance optimization script supporting fragment compaction, old-version cleanup, and `IVF_PQ` cosine vector indexing.
- **Multi-Agent Pipeline (`core/`)**
  - **Router / Planner**: Classifies queries into global portfolio analytics (`data/business_intelligence_global.json`), curated synthesis (`data/Documento_Dorado_SEIA.md`), or granular chunk retrieval (`seia_chunks`).
  - **Retriever Agent**: Executes hybrid vector + metadata-filtered queries against LanceDB (`seia_chunks`).
  - **Verifier & Synthesizer**: Grounds answers in retrieved RCA/EIA citations (`proyecto`, `numero_rca`, `fecha_rca`, `archivo_origen`) and enforces guardrails.
- **UI (`app.py`, `.streamlit/`)**
  - Streamlit chat interface with conversation memory and citation rendering.

## Project Structure

```text
seia_rag_v2/
├── .streamlit/config.toml
├── core/
│   ├── __init__.py
│   └── db_manager.py
├── data/
│   ├── business_intelligence_global.json
│   ├── Documento_Dorado_SEIA.md
│   └── lancedb_data/            # Git-ignored; auto-downloaded at runtime if missing
├── scripts/
│   └── optimize_lancedb.py
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure `.env` with your `OPENAI_API_KEY`, then run:

```bash
streamlit run app.py
```

## LanceDB Optimization

Inspect the local database safely (dry-run is the default):

```bash
python scripts/optimize_lancedb.py --dry-run
```

Apply compaction, old-version cleanup, and `IVF_PQ` index creation:

```bash
python scripts/optimize_lancedb.py --apply
```

## Docker Deployment

```bash
docker build -t seia-rag-v2 .
docker run -p 7860:7860 --env-file .env seia-rag-v2
```
