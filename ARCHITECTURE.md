# System Architecture: AI Medical RAG System

## 1. Overview

Use a modular monolith with two application processes: - Next.js
frontend (React + TypeScript). - FastAPI backend (Python + LangGraph).

The backend owns ingestion, retrieval, generation, persistence, workflow
orchestration, and safety checks. The frontend owns presentation and
user interaction. Ollama provides local model inference.

Docker Compose runs frontend, backend, and Ollama for local development.
Persist model weights and application data in volumes or mounted
directories.

## 2. High-level flow

``` text
Browser
  |
Next.js UI (React + TypeScript)
  | REST / JSON
FastAPI
  |
Application services
  |
LangGraph RAG workflow
  |-------------------------------|
  |               |               |
Guardrails     Retrieval       Generation
                  |               |
          FAISS + BM25         Ollama
          BGE-M3               Qwen3 4B
          BGE Reranker
                  |
          Retrieved chunks
          with source metadata
                  |
          Evidence grading
                  |
          Answer generation
                  |
          Answer/citation checks
                  |
          Grounded response
                  |
             FastAPI → UI

Ingestion:
PDF upload → validation → PyMuPDF/OCR → cleaning → chunking
→ BGE-M3 embeddings → FAISS + BM25 → SQLite metadata

Persistence:
SQLite: documents, chunk metadata, conversations, audit metadata.
LangGraph SQLite checkpointer: workflow state/checkpoints.
Filesystem: original PDFs, processed artifacts, FAISS files.
```

## 3. Technology and model choices

  Responsibility         Initial choice                  Notes
  ---------------------- ------------------------------- ------------------------------------
  UI                     Next.js + React + TypeScript    App Router
  Styling                Tailwind CSS                    Responsive UI
  API                    FastAPI + Pydantic              `/api/v1`
  Orchestration          LangGraph                       State and conditional routing
  LLM runtime            Ollama                          Local inference
  Query classification   Qwen3 4B                        Structured output; benchmark
  Query rewriting        Qwen3 4B                        Optional rewrite, bounded attempts
  Retrieval grading      Qwen3 4B                        Fallible model-assisted signal
  Answer generation      Qwen3 4B                        Grounded generation
  Answer grading         Qwen3 4B                        Supplement deterministic checks
  Embeddings             `BAAI/bge-m3`                   Sentence Transformers
  Vector index           FAISS                           Reuse compatible existing index
  Lexical search         BM25 (SQLite FTS5)              Exact terminology
  Reranker               `BAAI/bge-reranker-v2-m3`       Benchmark quality and latency
  PDF extraction         PyMuPDF                         Preserve page numbers
  OCR                    Tesseract                       Optional scanned-page fallback
  Persistence            SQLite                          Initial deployment
  Checkpointing          LangGraph SQLite checkpointer   Persist graph state
  Tests                  Pytest + Vitest                 Backend and frontend
  Containers             Docker Compose                  Local runtime
  CI                     GitHub Actions                  Lint, test, typecheck, build

Model IDs are configurable. Verify licenses, availability, hardware
requirements, and quality before adoption.

## 4. Document ingestion

1.  Receive upload through document API.
2.  Validate extension, content signature, size, and PDF readability.
3.  Generate server-side document ID and safe path.
4.  Calculate SHA-256 for duplicate detection.
5.  Extract page-level text with PyMuPDF.
6.  OCR pages with insufficient extractable text when enabled.
7.  Clean text while preserving headings, page numbers, and useful table
    structure.
8.  Chunk text with overlap and attach `document_id`, source name, page
    number/range, `chunk_id`, content hash, embedding model, and
    document version.
9.  Generate BGE-M3 embeddings in batches.
10. Update FAISS and BM25 indexes.
11. Persist document/chunk metadata in SQLite.
12. Mark ingestion indexed or failed.

FAISS index files and metadata must be versioned together. Validate
embedding dimensions and model identity before loading.

## 5. Query-time RAG

1.  FastAPI validates the request and authorized document scope.
2.  Input guardrails apply deterministic validation.
3.  LangGraph initializes query and conversation state.
4.  Qwen3 may classify intent and rewrite ambiguous queries.
5.  BGE-M3 embeds the query.
6.  FAISS performs dense retrieval; BM25 performs lexical retrieval.
7.  A documented score-fusion method combines candidates.
8.  BGE reranker reorders candidates.
9.  Qwen3 grades evidence relevance using structured output.
10. If evidence is weak, rewrite/retrieve again within a strict retry
    limit.
11. If evidence remains insufficient, return a no-answer response.
12. Qwen3 generates an answer using selected evidence.
13. Output checks validate response structure.
14. Deterministic citation validation maps citations to retrieved chunks
    and real page metadata.
15. Persist conversation/checkpoint/audit metadata under retention
    policy.
16. Return answer, sources, and evidence status.

## 6. LangGraph state and nodes

Suggested state: - `question` - `rewritten_query` - `conversation_id` -
`authorized_scope` - `retrieved_chunks` - `reranked_chunks` -
`evidence_grade` - `answer` - `citations` - `answer_grade` -
`retry_count` - `status` - `safe_error_code`

Initial nodes: - `input_guardrail` - `classify_query` -
`rewrite_query` - `retrieve` - `rerank` - `grade_retrieval` -
`generate_answer` - `grade_answer` - `validate_citations` -
`human_review` (only for defined review cases)

Routing: - Invalid input → safe refusal. - Relevant evidence →
generation. - Weak evidence with retries remaining → rewrite and
retrieve. - Weak evidence after retry budget → insufficient evidence. -
Unsupported answer or invalid citations → one controlled regeneration or
safe failure. - Review-required action → interrupt and await authorized
human review.

Model graders cannot override access control, privacy, or deterministic
citation checks.

## 7. Persistence

SQLite stores document records/status, versions/hashes, chunk metadata,
conversations, messages, and audit metadata. Filesystem stores
original PDFs, temporary uploads, processed artifacts, and FAISS files.
FAISS vector IDs must map to stable chunk IDs. Rebuild indexes from
source documents if compatibility checks fail.

## 8. API endpoints

-   `POST /api/v1/chat`
-   `POST /api/v1/chat/stream` (server-sent events: `stage`, then `answer` or `error`)
-   `POST /api/v1/documents`
-   `GET /api/v1/documents`
-   `GET /api/v1/documents/{document_id}`
-   `DELETE /api/v1/documents/{document_id}`
-   `GET /api/v1/documents/{document_id}/pages/{page_number}` (PNG of a PDF page)
-   `GET /api/v1/conversations`
-   `GET /api/v1/conversations/{conversation_id}`
-   `DELETE /api/v1/conversations/{conversation_id}`
-   `GET /api/v1/health`
-   `GET /api/v1/ready`

Use stable IDs, typed schemas, safe errors, explicit upload limits, and
authorization checks.

As built in Phase 4: plain functions orchestrate the steps, not LangGraph, because search
misses too few pages for a rewrite-and-retry loop to pay off. Section 6 applies only if that
changes. Uploads send the PDF as the request body with its URL-encoded name in `X-Filename`,
which allows the size limit to act while receiving and keeps temporary copies off the system
drive. A separate process reads each PDF. Errors have the form
`{"error": {"code", "message", "request_id"}}`.

## 9. Docker and GitHub Actions

Compose services: `frontend`, `backend`, and `ollama`. Persist Ollama
model cache, application data/uploads, FAISS indexes, and SQLite
database. Do not bake secrets, user documents, or model weights into
images. Use health checks and non-root users where practical. GPU access
is optional and host-dependent.

GitHub Actions PR checks: - Frontend: dependency install, lint,
TypeScript check, unit tests, production build. - Backend: dependency
install, Ruff, Pytest, configured type check. - Docker: Compose config
validation and frontend/backend image builds.

Mock model calls and use small fixtures in CI. Do not download large
model weights in standard CI jobs. Keep deployment/publishing separate
and protected.

## 10. Security, privacy, and medical safety

-   Treat uploads and retrieved text as untrusted.
-   Enforce access control before retrieval and document download.
-   Prevent path traversal and unsafe file handling.
-   Do not log raw document contents or sensitive questions by default.
-   Keep secrets outside Git and images.
-   Define deletion and retention for uploads, conversations, and
    checkpoints.
-   Do not use real patient data without appropriate lawful basis and
    safeguards.
-   Do not present output as diagnosis, prescription, or individualized
    treatment advice.
-   Return insufficient evidence when the corpus does not support an
    answer.
-   Show source/page citations and disclose uncertainty.
-   Human approval is a workflow control, not proof of clinical safety.

## 11. Deployment evolution

Start with local Docker Compose. If usage grows, consider PostgreSQL for
concurrent multi-user workloads, managed object storage, a dedicated
authentication provider, a job queue for sustained ingestion volume, and
expanded monitoring. Do not add distributed infrastructure without a
demonstrated need.

## 12. Authentication and authorization architecture

Use a first-party FastAPI authentication module for the MVP: password verification with Argon2id and signed short-lived JWT access tokens. Keep secrets in environment variables and require a strong signing key outside development. Do not place credentials in frontend storage; prefer secure HttpOnly SameSite cookies with CSRF protection if cookie auth is selected. If bearer tokens are used, keep them in memory and define refresh/revocation carefully.

Suggested endpoints:

- `POST /api/v1/auth/login`
- `POST /api/v1/auth/logout`
- `GET /api/v1/auth/me`
- `POST /api/v1/auth/password`
- `GET`, `POST /api/v1/users` and `PATCH /api/v1/users/{user_id}` (administrators only)

As built in Phase 5: a 30-minute JWT in an HttpOnly, SameSite=Strict cookie names a row in
`auth_sessions`, which every request checks. Signing out, disabling an account or changing a
password therefore works at once. A token in use is renewed until the session ends after 12
hours, so there is no refresh token. Changing requests also need the `X-CSRF-Token` header.
Administrators manage accounts but cannot read other people's documents or conversations.

Registration/admin provisioning is a deployment decision; disable open registration by default. Add `users` and optional `auth_sessions` records. Every protected route resolves the user from verified credentials. Authorization is checked in the service/repository layer for every document, conversation, message, upload, citation, and source download.

### Document ACL policy

Private-by-default. Documents with `visibility = library` are readable by every signed-in user and managed only by admins; the authorized scope for retrieval is owned + actively shared + library documents. `owner` can read/query/edit/re-ingest/share/revoke/delete; `editor` can read/query/edit/re-ingest; `viewer` can read/query. Only owner/admin can grant or revoke access. No public links in MVP. Filter document IDs by authenticated user + active ACL before FAISS and BM25 search. Reject unauthorized vector hits before context construction; re-check before source preview/download and citation response. Never rely on frontend filtering.

## 13. Canonical SQLite schema

Use SQLAlchemy 2.x models and Alembic migrations. UUID string primary keys, UTC timestamps, foreign keys, uniqueness constraints, and indexes are required. Enable SQLite foreign-key enforcement and evaluate WAL mode for local concurrency.

`page_number` is the position in the PDF; `page_label` is the number printed on the page.
`documents.status` is queued, processing, processed (chunked), indexed (searchable) or failed.
`owner_id` is empty for library books. Jobs have no `requested_by`: it is always the owner.

```text
users
  id PK, email UNIQUE, password_hash, display_name, role, is_active,
  created_at, updated_at, last_login_at

auth_sessions
  id PK, user_id FK -> users, created_at, expires_at, revoked_at

documents
  id PK, owner_id FK -> users, title, original_filename, storage_key,
  sha256, mime_type, size_bytes, page_count,
  visibility CHECK(private|library) DEFAULT private, status, version,
  created_at, updated_at, deleted_at;
  unique(owner_id, sha256), unique(sha256) for library documents

document_acl
  id PK, document_id FK -> documents, user_id FK -> users,
  role CHECK(owner|editor|viewer), granted_by FK -> users,
  created_at, revoked_at; unique active (document_id,user_id)

document_pages
  id PK, document_id FK -> documents, version, page_number, page_label,
  quality CHECK(ok|blank|unreadable), from_ocr, ocr_confidence, content;
  unique(document_id, version, page_number)

chunks
  id PK, document_id FK -> documents, version, page_start, page_end,
  page_label_start, page_label_end, from_ocr,
  chunk_index, text_hash, content, embedding_model, index_version,
  created_at; unique(document_id, version, chunk_index)

conversations
  id PK, user_id FK -> users, title, created_at, updated_at

messages
  id PK, conversation_id FK -> conversations, role, content, status,
  answer JSON (statements and page references, no passage text),
  created_at; index(conversation_id, created_at)

ingestion_jobs
  id PK, document_id FK -> documents,
  status, stage, error_code, started_at, finished_at

evaluation_runs
  id PK, dataset_version, ragas_version, evaluator_model,
  config_json, status, summary_json, created_at, finished_at

audit_events
  id PK, actor_user_id FK -> users nullable, action, resource_type,
  resource_id, outcome, request_id, created_at
```

`messages.content` and `chunks.content` are sensitive application data: protect access, avoid logging, and apply retention/deletion policy. For document deletion, remove/mark deleted the document, ACLs, chunks, associated index entries, and stored PDF according to policy. Conversation deletion must also remove associated messages and LangGraph checkpoints. Audit records should retain only minimum metadata and must not include raw medical text. FAISS files remain filesystem artifacts; SQLite is the source of truth for stable chunk/document mappings.

## 14. RAGAS evaluation design

RAGAS runs offline in `evaluation/`, never in the synchronous chat request path. Add a versioned dataset with `question`, `reference`, `reference_contexts`, `expected_document_ids`, and `expected_pages`; capture actual retrieved contexts, generated answer, and source metadata for each run. Use RAGAS metrics Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Noise Sensitivity where supported by the pinned version. Keep deterministic checks for citation validity, access scope, answer abstention, and retrieval Recall@K/Precision@K/MRR. Store run metadata and results in `evaluation_runs` and write machine-readable JSON/CSV plus a human-readable report under `evaluation/reports/` (reports containing sensitive content must remain local and ignored by Git).

Use Ollama/local evaluator models by default. Dataset and evaluator versions must be recorded because metric implementations and LLM judge outputs can change. Treat RAGAS as a quality signal, not clinical validation. Review failures manually and compare against a baseline before changing retrieval/generation settings.

## 15. Monitoring and observability

Instrument FastAPI and workflow boundaries with structured JSON logs and Prometheus metrics. Include request ID, route, status, duration, internal user ID, workflow stage, safe error code, and model identifier; exclude prompts, completions, retrieved passages, PDFs, passwords, access tokens, and patient identifiers. Metrics include API requests/errors/latency, ingestion counts and duration, retrieval/reranking/generation latency, retrieved candidate counts, abstention rate, citation validation failures, Ollama availability, and database readiness. Avoid high-cardinality labels such as user ID, document ID, or raw query.

Expose liveness `/api/v1/health`, readiness `/api/v1/ready`, and an internal-only `/api/v1/metrics`. Readiness checks database and Ollama availability; liveness only indicates process health. Start with local logs and Prometheus exposition; add a Prometheus/Grafana deployment only when operational needs justify it. Define retention, backups, restore drills, and incident response before production.
