# Hiring Automation RAG System (Work In Progress)

An AI-agentic RAG system that processes job postings, audits candidate resumes for security compliance, computes similarity/experience scores, and supports grounding-checked QA querying.

> [!WARNING]
> This project is currently a **Work In Progress (WIP)**. We are in the process of enhancing its local latency performance, resolving SQLite concurrent write locks, and tuning the reasoning quality to ensure full production readiness.

---

## Current Architecture

The system utilizes a **Hybrid LLM design** to combine high-accuracy reasoning with free, heavy-duty processing:

1. **Supervisor Chat Agent (Gemini 3.5 Flash)**: Acts as the router/coordinator. Running on Gemini ensures 100% reliable ReAct tool-calling loops and eliminates the tool-hallucination errors common in smaller local models.
2. **Heavy-Duty Pipelines (Local Ollama Llama 3.2 3B)**: Background tasks (CV extraction, skill auditing, and Self-RAG retrievals) run locally on Ollama to bypass AI Studio daily API quotas.
3. **Database Layer (SQLite)**: Stores session state, job requirement extractions, candidate metadata profiles, and pre-calculated composite scores.
4. **Vector Store & Embeddings (Chroma DB + HuggingFace)**: Uses local **Chroma DB** to store and query candidate vectors. Embeddings are generated locally using HuggingFace's **`sentence-transformers/all-MiniLM-L6-v2`** model.
5. **Multi-Representation RAG**: CV profiles are split and indexed in two distinct vector spaces—the full profile summaries (representing general skills) and isolated work experience chunks (capturing detailed project duties), enabling high-precision semantic mapping.
6. **Observability (LangSmith)**: Connected to the LangSmith EU server to capture nested, visual execution traces of both cloud and local model runs for end-to-end traceability.

---

## Requirements

Ensure you have:
- **uv**: Fast Python package manager.
- **agents-cli**: Google Agent CLI (`uv tool install google-agents-cli`).
- **Ollama**: Running locally with `llama3.2` pulled.

---

## Quick Start

1. Set up dependencies:
   ```bash
   agents-cli install
   ```
2. Configure your environment in a `.env` file (see `.env.example`).
3. Run the agent playground locally:
   ```bash
   agents-cli playground
   ```
4. Access the testing console at [http://127.0.0.1:8080](http://127.0.0.1:8080).

---

## Current Problems & Production Readiness Roadmap

Below are the key items we are addressing to make this system production-ready:

### 1. LLM Reasoning Reliability: Education Gate False Flags
* **The Issue**: Candidates with degrees in highly technical majors like **Information Technology (IT)** or **Computer Science (CS)** are occasionally flagged for gate mismatches when the job description specifies a "Bachelor's degree in Engineering or another analytical field". Small 3B models lack the contextual mapping to treat IT/CS as analytical engineering fields automatically.
* **The Solution**: Refine the evaluation prompt templates in `app/scoring.py` to include few-shot classification examples and explicitly define CS, IT, and Mathematics as valid engineering/analytical fields.

### 2. High Latency: Sequential Processing loops
* **The Issue**: Processing and ranking 15 candidates currently takes 45–60 seconds because candidate parsing and grading run sequentially inside a synchronous `for` loop ($O(N)$ latency).
* **The Solution**: Migrate loops to a concurrent thread pool (`concurrent.futures.ThreadPoolExecutor`) to run API operations in parallel. This will reduce overall batch runtime to $O(1)$ latency (roughly **3–5 seconds total** for all candidates).

### 3. Database Locks: SQLite Concurrency
* **The Issue**: Running ingestion and scoring in parallel will cause threads to write to SQLite at the same time, leading to `sqlite3.OperationalError: database is locked`.
* **The Solution**: Enable **WAL (Write-Ahead Logging)** mode on SQLite and increase the database busy timeout config to 30 seconds.

### 4. Context Window Truncations
* **The Issue**: Ollama defaults to a 2,048 context window for Llama 3.2. Long candidate resumes combined with multiple retrieved chunks will get truncated, leading to silent QA hallucinations.
* **The Solution**: Explicitly set the `num_ctx` payload parameter to `8192` or higher in the local client generator configurations.

### 5. Scanned / Image-only PDFs
* **The Issue**: Scanned PDF resumes extract as empty strings, bypassing the pipeline.
* **The Solution**: Add an OCR fallback check using a library like Tesseract.

---

## Evaluation Suite (`agents-cli eval`)

To run evaluations, catch regressions, and verify improvements:

1. **Synthesize test data**:
   ```bash
   agents-cli eval dataset synthesize
   ```
2. **Run agent execution**:
   ```bash
   agents-cli eval generate
   ```
3. **Grade results**:
   ```bash
   agents-cli eval grade
   ```
4. **Compare before/after prompt changes**:
   ```bash
   agents-cli eval compare <before_results>.json <after_results>.json
   ```
