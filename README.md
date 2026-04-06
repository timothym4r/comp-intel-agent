# Competitive Intelligence Agent

FastAPI backend for ingesting competitor documents, extracting grounded structured intelligence, indexing content for retrieval, and answering questions through either retrieval-augmented generation or safe NL-to-SQL.

This project was designed for an Applied AI Engineer take-home exercise with an emphasis on reliability, modularity, provenance, and clear failure behavior over feature breadth.

## Project Overview

The system processes unstructured PDF and Markdown documents from a local folder and supports two complementary ways of querying them:

- RAG over document chunks for open-ended questions, summaries, trends, and evidence-based answers
- NL-to-SQL over structured SQLite tables for tabular, filtering, and comparison-style questions

Every stage is designed to preserve grounding metadata so outputs can be traced back to the original file, page, and chunk.

## Architecture

The application is organized as small, focused modules:

- `app/api`
  FastAPI routes, request/response schemas, and exception handling
- `app/ingestion`
  PDF loading, page rendering, page-aware chunking, and JSONL output
- `app/extraction`
  Evidence-backed structured extraction with validation and normalization
- `app/db`
  SQLite schema initialization and persistence helpers
- `app/retrieval`
  Embedding generation, ChromaDB indexing, and top-k retrieval
- `app/nl_sql`
  Natural-language-to-SQL planning, SQL validation, execution, and answer formatting
- `app/services`
  RAG service, unified `/ask` routing, and cross-cutting orchestration

## End-to-End Pipeline

### 1. Ingestion

PDF and Markdown files are read from `data/raw/`.

For each source document:

- text is extracted page by page
- page text is normalized
- page-aware chunks are created without crossing page boundaries
- chunk metadata is preserved:
  - `chunk_id`
  - `file_name`
  - `page_number`
  - `source_path`
  - `image_path`

Normalized chunks are written to:

- `data/processed/chunks.jsonl`

Markdown files are ingested as heading-aware pseudo-pages so they can flow through the same chunking, retrieval, and extraction pipeline.

### 2. Rendering

Each PDF page is also rendered to PNG when possible.

Rendered page images are stored in:

- `data/processed/pages/<pdf-slug>/page_0001.png`

These images are not used for OCR. They exist to support multimodal extraction or future UI/debugging workflows.

### 3. Extraction

The extraction layer operates chunk-by-chunk and produces zero or more validated `competitor_insights` records with exact provenance.

Structured fields include:

- `competitor_name`
- `feature_name`
- `price_value`
- `price_currency`
- `pros`
- `cons`

Grounding fields include:

- `evidence_text`
- `file_name`
- `page_number`
- `chunk_id`
- `image_path`
- `confidence`
- `ambiguity_flag`

Important behavior:

- uncertain values are left `null`
- unsupported values are never fabricated
- ambiguous evidence is explicitly marked
- by default, extraction also refreshes SQLite automatically from the latest chunk and extraction outputs

### 4. SQLite

SQLite stores both chunk provenance and validated structured outputs.

Tables:

- `document_chunks`
- `competitor_insights`

This supports:

- downstream SQL-style querying
- auditable provenance
- clean separation between unstructured retrieval and structured analytics

### 5. ChromaDB

Chunk text is embedded and indexed into ChromaDB.

Metadata stored alongside vectors includes:

- `chunk_id`
- `file_name`
- `page_number`
- `source_path`
- `image_path`

This enables grounded retrieval for RAG responses.

### 6. RAG

For open-ended document questions, the system:

1. retrieves top-k relevant chunks from ChromaDB
2. builds a grounded prompt from only those chunks
3. generates an answer from retrieved context only
4. returns the answer plus retrieved chunks and citations

If the retrieved context is insufficient, the system returns uncertainty instead of guessing.

### 7. NL-to-SQL

For structured questions, the system:

1. maps the question to a SQL query using a rule-based planner by default
2. optionally supports an OpenAI-compatible planner via environment variables
3. validates the SQL before execution
4. runs only safe read-only queries against SQLite
5. returns the SQL, rows, and a grounded answer based only on those rows

### 8. Unified `/ask` Routing

The `/ask` endpoint performs lightweight routing:

- SQL for structured/filtering/comparison questions
- RAG for summaries, explanations, trends, and document-style questions
- low-confidence cases default to RAG and surface routing rationale in the response

## Provenance And Grounding

Grounding is a core design goal of this project.

Every chunk keeps direct provenance:

- source file
- page number
- chunk ID
- source path
- rendered page image path when available

Every extracted structured record keeps:

- the exact chunk it came from
- page/file provenance
- copied evidence text
- a confidence score
- an ambiguity flag

RAG responses return:

- the final answer
- retrieved chunks
- citation metadata for the supporting chunks

This makes the outputs inspectable and reduces hallucination risk.

## Safe SQL Validation

The NL-to-SQL path is validator-first.

Generated SQL must pass these constraints before execution:

- only a single statement is allowed
- only `SELECT` or `WITH ... SELECT` is allowed
- `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, and other dangerous commands are rejected
- only project tables are accessible:
  - `document_chunks`
  - `competitor_insights`
- only known schema columns are allowed
- column references must be qualified with table aliases

If the question cannot be mapped safely, the system returns a safe failure response instead of executing anything risky.

## Setup

### Local Development

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### Typical Local Pipeline

1. Place PDFs or Markdown files in `data/raw/`
2. Start the API
3. Call:
   - `POST /ingest`
   - `POST /extract`
   - `POST /index`
4. Query with:
   - `POST /ask_rag`
   - `POST /ask_sql`
   - `POST /ask`

## Docker

Build and run:

```bash
cp .env.example .env
docker compose up --build
```

Detached mode:

```bash
docker compose up --build -d
```

Stop:

```bash
docker compose down
```

The Docker setup uses a single bind mount:

- local `./data` -> container `/app/data`

This keeps the following persistent between runs:

- `./data/raw`
- `./data/processed`
- `./data/chroma`
- `./data/competitive_intel.db`

## Environment Variables

The main configuration lives in `.env.example`.

Important variables:

- `CIA_SQLITE_URL`
  SQLite database location
- `CIA_CHROMA_PERSIST_DIRECTORY`
  Chroma persistence directory
- `CIA_RAW_DATA_DIRECTORY`
  input document directory
- `CIA_CHUNKS_OUTPUT_PATH`
  chunk JSONL output
- `CIA_EXTRACTIONS_OUTPUT_PATH`
  extraction JSONL output
- `CIA_AUTO_LOAD_SQLITE_AFTER_EXTRACT`
  when `true`, extraction automatically refreshes SQLite from the latest JSONL outputs
- `CIA_EMBEDDING_PROVIDER`
  embedding provider, defaults to `local_hash`
- `CIA_RAG_MODEL`
  optional model for RAG answer synthesis
- `CIA_NL_SQL_PROVIDER`
  SQL planner provider, defaults to `rule_based`
- `CIA_OPENAI_BASE_URL`, `CIA_OPENAI_API_KEY`, `CIA_OPENAI_MODEL`
  optional extraction provider configuration

By default, the project runs locally without requiring external model APIs.

## Python Version

The project targets Python 3.10+.

## Example API Calls

### Health

```bash
curl http://127.0.0.1:8000/health
```

### Ingest Documents

```bash
curl -X POST http://127.0.0.1:8000/ingest
```

### Extract Structured Records

```bash
curl -X POST http://127.0.0.1:8000/extract
```

This writes `data/processed/extractions.jsonl` and, by default, refreshes SQLite automatically.

### Index Chunks Into ChromaDB

```bash
curl -X POST http://127.0.0.1:8000/index
```

### Ask With RAG

```bash
curl -X POST http://127.0.0.1:8000/ask_rag \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the report say about mobile game revenue in 2024 and 2028?","top_k":3}'
```

### Ask With NL-to-SQL

```bash
curl -X POST http://127.0.0.1:8000/ask_sql \
  -H "Content-Type: application/json" \
  -d '{"question":"How many document chunks are stored?"}'
```

### Ask With Unified Routing

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Show documents"}'
```

## Example Response Shapes

### `/ask_rag`

Returns:

- `answer`
- `uncertainty_flag`
- `retrieved_chunks`
- `citations`

### `/ask_sql`

Returns:

- `generated_sql`
- `validated_sql`
- `rows`
- `answer`
- `success`

### `/ask`

Returns:

- `selected_mode`
- `routing_confidence`
- `routing_reason`
- `answer`
- `rag_response` or `sql_response`

## Design Decisions

- Small modules over a monolithic script
  Each pipeline stage is isolated and testable.
- Validator-first SQL execution
  SQL generation is never trusted without schema-aware validation.
- Provenance everywhere
  Chunk/page/file lineage is preserved throughout ingestion, extraction, retrieval, and answers.
- Useful local defaults
  The project can run without external APIs through fallback extraction, local hashing embeddings, and rule-based SQL planning.
- Conservative behavior over optimistic behavior
  Sparse outputs are preferred over fabricated outputs.

## Notes On The Provided Documents

Some of the provided documents are market or genre reports rather than explicit competitor pricing sheets.

That means:

- structured extraction may be sparse or empty by design
- SQLite `competitor_insights` may remain thin until more competitor-specific documents are added

This is expected behavior, not necessarily a pipeline failure.

Those same documents are still highly useful for:

- grounded retrieval
- report summarization
- trend and outlook questions
- evidence-based RAG answers

## Limitations And Future Improvements

- The default extraction fallback is intentionally conservative and may miss nuanced structured signals without an LLM.
- The current `/ask` router is heuristic-based rather than learned.
- NL-to-SQL supports safe project-schema queries, but the default planner only handles a focused subset of structured question patterns.
- Some PDFs may have weak text extraction if the underlying source text is poor; OCR is intentionally out of scope here.
- The current RAG answer fallback is extractive and can be less polished than an LLM-backed synthesis path.
- Markdown ingestion is supported, but it treats heading-delimited sections as pseudo-pages rather than reconstructing full document layout.

Potential next improvements:

- stronger multimodal extraction prompts and post-processing
- richer SQL planning coverage with the same safety guarantees
- richer Markdown parsing for complex documents
- more comprehensive pytest coverage once the local pytest runtime issue is resolved
- optional document upload endpoints for easier evaluator workflows
