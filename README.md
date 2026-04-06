# Competitive Intelligence Agent

FastAPI backend for ingesting competitor documents, extracting grounded structured intelligence, indexing content for retrieval, and answering questions through either retrieval-augmented generation or safe NL-to-SQL.

This project was designed for an Applied AI Engineer take-home exercise with an emphasis on reliability, modularity, provenance, and clear failure behavior over feature breadth.

## Project Overview

The system processes unstructured PDF and Markdown documents from a local folder and supports two complementary ways of querying them:

- RAG over document chunks for open-ended questions, summaries, trends, and evidence-based answers
- NL-to-SQL over structured SQLite tables for tabular, filtering, and comparison-style questions

The implementation uses LangChain Core in a narrow, explicit way for:

- extraction prompt construction and structured output parsing
- grounded RAG prompt construction and answer parsing
- NL-to-SQL prompt orchestration

Storage, retrieval, API routing, provenance handling, and SQL safety remain in explicit application code.

Every stage is designed to preserve grounding metadata so outputs can be traced back to the original file, page, and chunk.

## Architecture

Simple system flow:

```text
data/raw (PDF, Markdown)
        |
        v
   Ingestion + Rendering
        |
        v
data/processed/chunks.jsonl  ----->  ChromaDB  ----->  Retrieval  ----->  /ask_rag
        |
        v
   Extraction Agent
        |
        v
data/processed/extractions.jsonl
        |
        v
      SQLite  <-----------------------------------------------  /ask_sql
        ^
        |
     /ask router chooses RAG or SQL based on question type
```

The application is organized as small, focused modules:

- `app/api`
  FastAPI routes, request/response schemas, and exception handling
- `app/core`
  settings, logging, and small shared LangChain utilities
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

The extraction layer operates chunk-by-chunk through a small agent-style pipeline:

1. observe the chunk and choose an extraction strategy
2. propose candidate records with either an LLM-backed or heuristic path
3. ground and validate each candidate before it is written or persisted

The output is zero or more validated `competitor_insights` records with exact provenance.

Structured fields include:

- `competitor_name`
- `feature_name`
- `price`
- `advantages`
- `disadvantages`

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
- LangChain Core is used for prompt templating and structured output parsing in the LLM-backed extraction path
- the public extraction artifact keeps the reviewer-facing contract: `competitor_name`, `feature_name`, `price`, `advantages`, and `disadvantages`
- SQLite still stores normalized internal columns for SQL-friendly querying, including `price_value` / `price_currency` and `pros` / `cons`

### 4. SQLite

SQLite stores both chunk provenance and validated structured outputs.

Tables:

- `document_chunks`
- `competitor_insights`

The SQLite schema keeps normalized internal columns for downstream SQL work:

- `price_value`
- `price_currency`
- `pros`
- `cons`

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

LangChain Core is used here for:

- grounded prompt construction
- structured answer parsing in the LLM-backed path

### 7. NL-to-SQL

For structured questions, the system:

1. maps the question to a SQL query using a rule-based planner by default
2. optionally supports an OpenAI-compatible planner via environment variables
3. validates the SQL before execution
4. runs only safe read-only queries against SQLite
5. returns the SQL, rows, and a grounded answer based only on those rows

LangChain Core is used in the LLM-backed SQL planner for prompt orchestration and structured SQL plan parsing.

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

Because extraction now auto-refreshes SQLite by default, a separate manual DB load step is usually not required in the normal API flow.

To reproduce the examples in this README with the included sample dataset:

```bash
cp -R data/raw_example/. data/raw/
```

## Docker

### Run With Docker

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

Recommended Docker smoke test:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ingest
curl -X POST http://127.0.0.1:8000/extract
curl -X POST http://127.0.0.1:8000/index
```

Then verify both query paths:

```bash
curl -X POST http://127.0.0.1:8000/ask_rag \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main market trends in these reports?","top_k":8}'
```

```bash
curl -X POST http://127.0.0.1:8000/ask_sql \
  -H "Content-Type: application/json" \
  -d '{"question":"How many insight records are stored?"}'
```

The Docker setup uses a single bind mount:

- local `./data` -> container `/app/data`

This keeps the following persistent between runs:

- `./data/raw`
- `./data/processed`
- `./data/chroma`
- `./data/competitive_intel.db`

The compose setup also includes a `/health`-based healthcheck for the API container.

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
  embedding provider, defaults to `openai_compatible`
- `CIA_RAG_PROVIDER`
  answer synthesis mode, defaults to `openai_compatible`
- `CIA_RAG_MODEL`
  optional model for RAG answer synthesis
- `CIA_NL_SQL_PROVIDER`
  SQL planner provider, defaults to `openai_compatible`
- `CIA_OPENAI_BASE_URL`, `CIA_OPENAI_API_KEY`, `CIA_OPENAI_MODEL`
  shared provider configuration used by extraction and, by default, the model-backed retrieval, RAG, and NL-to-SQL paths

Recommended setup: provide OpenAI-compatible credentials in `.env`.

That is the intended path for the strongest extraction quality, better embeddings, better RAG answers, and stronger NL-to-SQL generation.

The codebase still contains fallback behavior for cases where provider credentials are missing, but that mode should be treated as a degraded compatibility path rather than the recommended submission configuration.

When provider credentials are configured, the project can use:

- model-backed extraction
- model-backed embeddings
- model-backed RAG answer synthesis
- model-backed NL-to-SQL generation

## Python Version

The project targets Python 3.10+.

## Recommended `.env` Setup

For the best results, fill in these values in `.env`:

```env
CIA_OPENAI_BASE_URL=https://api.openai.com/v1
CIA_OPENAI_API_KEY=your_key_here
CIA_OPENAI_MODEL=gpt-5.4-mini
```

The provided `.env.example` is intentionally configured so that embeddings, RAG, and NL-to-SQL all use the shared OpenAI-compatible settings by default.

The default embedding recommendation is `text-embedding-3-small`, which keeps the Chroma collection dimension aligned at `1536` while remaining lighter-weight than `text-embedding-3-large`.

If these values are left blank, the system can still fall back to local or heuristic behavior, but answer quality and structured extraction quality will usually be noticeably weaker.

## Example Inputs And Outputs

### Example Input Documents

This repository includes a concrete example dataset in `data/raw_example/` with these 7 files:

- `EN-State-of-Mobile-Game-Market-Outlook-2024-Report.pdf`
- `State-of-Mobile-Games-in-SEA-2024-Report.pdf`
- `analytics_competitors.md`
- `ai_tools.md`
- `cloud_storage.md`
- `collaboration_tools.md`
- `mobile_games.md`

To run the pipeline locally or in Docker, copy these files into `data/raw/`.

These inputs are intentionally mixed. Some are closer to competitor intelligence notes, while others are broader market reports. That is why structured extraction may be rich for some files and sparse for others.

### Example Chunk Output

Example row from `data/processed/chunks.jsonl` after ingestion:

```json
{
  "chunk_id": "en-state-of-mobile-game-market-outlook-2024-report_p2_c0",
  "file_name": "EN-State-of-Mobile-Game-Market-Outlook-2024-Report.pdf",
  "page_number": 2,
  "source_path": "data/raw/EN-State-of-Mobile-Game-Market-Outlook-2024-Report.pdf",
  "image_path": null,
  "text": "© 2024 Sensor Tower Inc. - All Rights Reserved\nSensor Tower\n—\nThis report provides an in-depth analysis of the global mobile game market for 2023 on both the App Store and Google Play, as well as the outlook for the global mobile game market from 2024 to 2028..."
}
```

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

### Example Extraction Output

Example validated extraction record written to `data/processed/extractions.jsonl`:

```json
{
  "competitor_name": "MONOPOLY GO!",
  "feature_name": null,
  "price": null,
  "advantages": null,
  "disadvantages": null,
  "evidence_text": "the popularity of casual games such as\nMONOPOLY GO!",
  "file_name": "EN-State-of-Mobile-Game-Market-Outlook-2024-Report.pdf",
  "page_number": 7,
  "chunk_id": "en-state-of-mobile-game-market-outlook-2024-report_p7_c0",
  "image_path": null,
  "confidence": 0.95,
  "ambiguity_flag": false
}
```

### Index Chunks Into ChromaDB

```bash
curl -X POST http://127.0.0.1:8000/index
```

### Ask With RAG

```bash
curl -X POST http://127.0.0.1:8000/ask_rag \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main market trends in these reports?","top_k":8}'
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

## Testing

The repository includes a lightweight pytest suite covering:

- extraction schema validation
- extraction-to-SQLite persistence
- SQLite schema initialization
- SQL safety validation
- one ingestion utility
- Markdown ingestion utility
- one retrieval sanity check with stubs
- FastAPI `/health`
- `/ask` routing mode selection

Typical command:

```bash
python -m pytest -q
```

## Example Response Shapes

## Concrete Example SQL And Final Answers

Example SQL generated by the NL-to-SQL layer for:

```text
How many document chunks are stored?
```

```sql
SELECT COUNT(*) AS result_count
FROM document_chunks AS dc
```

Example grounded final answer:

```text
The query result is result_count = 180.
```

Concrete `/ask_sql` example from a recent run:

Request:

```bash
curl -X POST http://127.0.0.1:8000/ask_sql \
  -H "Content-Type: application/json" \
  -d '{"question":"How many insight records are stored?"}'
```

Response:

```json
{
  "question": "How many insight records are stored?",
  "generated_sql": "SELECT COUNT(*) AS insight_record_count FROM competitor_insights AS ci;",
  "validated_sql": "SELECT COUNT(*) AS insight_record_count FROM competitor_insights AS ci",
  "rows": [
    {
      "insight_record_count": 160
    }
  ],
  "answer": "The query result is insight_record_count = 160.",
  "success": true
}
```

Another concrete SQL-style example:

Question:

```text
List advantages
```

Representative SQL shape:

```sql
SELECT ci.competitor_name, ci.pros AS advantages, ci.file_name, ci.page_number, ci.chunk_id
FROM competitor_insights AS ci
WHERE ci.pros IS NOT NULL
ORDER BY ci.competitor_name ASC
LIMIT 25
```

Concrete `/ask_rag` example from a recent run:

Request:

```bash
curl -X POST http://127.0.0.1:8000/ask_rag \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main market trends in these reports?","top_k":8}'
```

Response excerpt:

```json
{
  "question": "What are the main market trends in these reports?",
  "answer": "The retrieved reports indicate these main market trends:\n- The mobile game market analysis covers global 2023 performance and the outlook for 2024–2028, including revenue trends and genre performance.\n- In Southeast Asia, mid-core mobile game downloads grew significantly from January to August 2024.\n- Simulation, arcade, puzzle, and lifestyle games made up 67% of total downloads in Southeast Asia.\n- Downloads of simulation, strategy, shooting, and RPG games increased by 11%, 14%, 6%, and 7%, respectively.\n- On the revenue side in Southeast Asia, strategy and RPG games together accounted for 47% of total revenue, but both declined period-over-period by 3% and 9%.\n- Sports mobile games were a standout growth area in Southeast Asia, with revenue up 39% period-over-period and reaching 9% of total mobile game revenue.\n\nThe reports also say they analyze top genres such as Puzzle, RPG, and Strategy globally, but the retrieved text does not provide more detailed global trend figures.",
  "uncertainty_flag": true
}
```

That response is returned together with `retrieved_chunks` and `citations`.

### Example `/ask` Prompt

Concrete `/ask` example from a recent run:

Request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How many insight records are stored?"}'
```

Response:

```json
{
  "question": "How many insight records are stored?",
  "selected_mode": "sql",
  "routing_confidence": 0.75,
  "routing_reason": "The question looks structured and table-oriented, so SQL is the safer first path.",
  "clarification_suggested": false,
  "answer": "The query result is insight_record_count = 160.",
  "rag_response": null,
  "sql_response": {
    "question": "How many insight records are stored?",
    "generated_sql": "SELECT COUNT(*) AS insight_record_count FROM competitor_insights AS ci;",
    "validated_sql": "SELECT COUNT(*) AS insight_record_count FROM competitor_insights AS ci",
    "rows": [
      {
        "insight_record_count": 160
      }
    ],
    "answer": "The query result is insight_record_count = 160.",
    "success": true
  }
}
```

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
  The project can still run in a degraded mode without provider credentials, which is useful for debugging and local smoke tests.
- Minimal LangChain usage
  LangChain Core is used only where it adds value for orchestration, while critical safety and persistence paths remain explicit.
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

- Best performance depends on providing OpenAI-compatible credentials for extraction, embeddings, RAG, and NL-to-SQL.
- The fallback extraction path is intentionally conservative and may miss nuanced structured signals without an LLM.
- The current `/ask` router is heuristic-based rather than learned.
- NL-to-SQL supports safe project-schema queries, but the default planner only handles a focused subset of structured question patterns.
- Some PDFs may have weak text extraction if the underlying source text is poor; OCR is intentionally out of scope here.
- The fallback RAG answer path is extractive and can be less polished than the recommended model-backed synthesis path.
- Markdown ingestion is supported, but it treats heading-delimited sections as pseudo-pages rather than reconstructing full document layout.
- The local hash embedder is useful for offline development, but retrieval quality is meaningfully better with a production embedding provider.
- Some provided source documents are market or genre reports rather than explicit competitor pricing sheets, so structured extraction can remain sparse even when the pipeline is working correctly.
- Some extracted rows may contain only a competitor name or a single grounded feature mention when the source text does not support richer structured fields. This is an intentional precision-over-recall choice.
- The extraction agent is deliberately lightweight and deterministic in shape; it is not a broad autonomous agent with tool use or long-horizon planning.

Potential next improvements:

- stronger multimodal extraction prompts and post-processing
- richer SQL planning coverage with the same safety guarantees
- richer Markdown parsing for complex documents
- more comprehensive pytest coverage once the local pytest runtime issue is resolved
- optional document upload endpoints for easier evaluator workflows
