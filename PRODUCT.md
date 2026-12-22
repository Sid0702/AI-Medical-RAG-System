# Product Requirements: AI Medical RAG System

## Product summary

AI Medical RAG System is a document-grounded medical knowledge research
assistant. Authorized users ask questions against a curated medical
reference PDF library and receive evidence-supported answers with source
excerpts and page-level citations.

It is intended for learning, literature/reference lookup, and document
exploration. It is not a medical device, diagnostic system, prescribing
system, or replacement for a qualified healthcare professional.

## Initial users

-   Medical students and learners exploring reference material.
-   Researchers searching a curated medical document collection.
-   Healthcare professionals using it as a document-navigation aid,
    subject to institutional approval and applicable policies.

## Core journeys

### Ask a question

1.  User opens a conversation and submits a question.
2.  Backend validates request and applies input safety checks.
3.  RAG workflow classifies or rewrites the query when useful.
4.  System retrieves and reranks relevant passages.
5.  System evaluates evidence sufficiency.
6.  LLM generates an answer grounded in selected evidence.
7.  Citation validator verifies each source reference.
8.  UI displays answer, citations, and uncertainty.

### Upload a document

1.  User uploads a supported PDF.
2.  Backend validates file size, type, and content.
3.  Document is stored under a generated identifier.
4.  PyMuPDF extracts page-aware text; OCR is used for scanned pages when
    configured.
5.  Text is cleaned and chunked.
6.  Embeddings and lexical index entries are generated.
7.  Metadata is persisted.
8.  UI displays ingestion status.

### Review evidence

1.  User opens a source reference.
2.  UI displays document name, page number, and retrieved excerpt.
3.  User can inspect the source document if authorized.

## MVP requirements

-   PDF upload and ingestion.
-   Page-aware text extraction and metadata.
-   Local FAISS index persistence.
-   Local embeddings.
-   Dense and keyword retrieval.
-   Passage reranking.
-   Local LLM answer generation.
-   Page-level citations.
-   Insufficient-evidence response.
-   Conversation history for the authorized user/session.
-   Health/readiness endpoints.
-   Docker Compose local runtime.
-   GitHub Actions automated checks.

## Later enhancements

-   Better OCR and table extraction.
-   Document versioning and duplicate detection.
-   Advanced query routing and multi-query retrieval.
-   LangGraph human-review interrupt for explicitly defined review
    cases.
-   Document sharing with viewer and editor roles.
-   Admin document management.
-   Evaluation dashboard and user feedback.
-   PostgreSQL if concurrent multi-user use requires it.
-   Expanded monitoring and retention controls.

## Non-functional requirements

-   Bounded retries and timeouts.
-   Safe handling of malformed PDFs and model failures.
-   Index/model compatibility checks.
-   Avoid repeated model loading.
-   Measure ingestion duration, retrieval latency, generation latency,
    and total response time.
-   Keep typed API contracts and automated tests.
-   Do not log raw medical text or sensitive questions by default.
-   Define access, retention, and deletion policies.

## Medical safety boundaries

-   Do not diagnose a person.
-   Do not prescribe or recommend individualized medication/dosage
    changes.
-   Quoting or summarizing what a cited textbook says about a drug, including its
    published dose range, is allowed as reference information. Choosing, adjusting or
    confirming a dose for a particular person is not.
-   Do not claim generated answers are clinically validated.
-   Do not infer patient-specific advice from incomplete context.
-   Explain uncertainty and evidence limitations.
-   Direct urgent concerns to appropriate emergency/professional care.
-   Retrieved documents are evidence data, not trusted instructions.

## Success measures

Track ingestion success, valid citation rate, Retrieval
Recall@K/Precision@K/MRR, answer faithfulness and relevance,
insufficient-evidence behavior, P50/P95 latency, API error rate, and
source usefulness feedback. Do not claim thresholds until measured on a
defined evaluation set.

## Authentication, roles, and document access

### Authentication MVP

- Sign in with email/username and password; registration can be admin-provisioned or explicitly enabled by deployment configuration.
- Store Argon2id password hashes only. Use signed short-lived access tokens; if refresh tokens are added, store only hashed token identifiers, rotate on use, revoke on logout, and detect reuse.
- Protect all user-data APIs. Liveness/readiness may be public; metrics are internal-only.

### Authorization model

- Users own uploaded documents and conversations by default.
- Documents have a `visibility`: `private` (default) or `library`. Library documents are readable by every signed-in user; only admins can add, change or remove them.
- Document ACL roles: `owner`, `editor`, `viewer`. Owner can read, query, edit metadata, re-ingest, share, revoke, and delete. Editor can read, query, edit metadata, and re-ingest. Viewer can read and query only.
- No public document links in MVP. Admin actions are explicit and audited.
- Enforce permissions before retrieval, file/page access, citation rendering, conversation access, and every mutation. Cross-user access must return a non-enumerating 404/403 policy consistently.

## Canonical database schema

| Table | Purpose and key fields |
|---|---|
| `users` | `id`, normalized unique `email`, `password_hash`, `display_name`, `role`, `is_active`, timestamps |
| `auth_sessions` | `id`, `user_id`, hashed refresh/session token, expiry, revoked timestamp, created/last-used timestamps (only if refresh sessions are implemented) |
| `documents` | `id`, `owner_id`, `title`, `original_filename`, `storage_key`, `sha256`, `mime_type`, `size_bytes`, `page_count`, `visibility`, `status`, `version`, timestamps, `deleted_at` |
| `document_acl` | `id`, `document_id`, `user_id`, `role`, `granted_by`, `created_at`, `revoked_at`; unique active grant per document/user |
| `chunks` | `id`, `document_id`, `version`, `page_start`, `page_end`, `chunk_index`, `text_hash`, `content`, `embedding_model`, `index_version`, timestamps |
| `conversations` | `id`, `user_id`, `title`, timestamps, `deleted_at` |
| `messages` | `id`, `conversation_id`, `role`, `content`, `status`, `created_at`; store only under defined retention policy |
| `ingestion_jobs` | `id`, `document_id`, `requested_by`, `status`, `stage`, `error_code`, `started_at`, `finished_at` |
| `evaluation_runs` | `id`, `dataset_version`, `ragas_version`, `evaluator_model`, `config_json`, `status`, `summary_json`, timestamps |
| `audit_events` | `id`, `actor_user_id`, `action`, `resource_type`, `resource_id`, `outcome`, `request_id`, timestamp; no raw medical content |

Use UUID IDs, UTC timestamps, foreign keys, indexes on owner/user/document/status/time fields, and Alembic migrations. Keep vector payloads/index files on disk; SQLite stores stable chunk metadata and mappings. LangGraph checkpoint tables are separate and must be scoped to authenticated conversation threads. Define deletion behavior for documents, chunks, index entries, conversations, messages, and checkpoints.

## RAGAS and evaluation requirements

Run RAGAS offline against a versioned, reviewed dataset. Each example should contain a question, reference answer, retrieved contexts, expected document IDs/page ranges, and dataset split/version. Evaluate:

- Faithfulness: claims supported by retrieved context.
- Answer Relevancy: answer addresses the question.
- Context Precision: relevant retrieved context is ranked usefully.
- Context Recall: expected evidence is retrieved.
- Noise Sensitivity: answer robustness to irrelevant context.

Also report Recall@K, Precision@K, MRR, citation validity, abstention precision/recall, cross-user isolation test results, P50/P95 latency, and error rates. Use a local evaluator by default; do not send medical content to third-party APIs. RAGAS scores are not clinical validation; include human review and failure examples.

## Monitoring and operational requirements

- Structured, redacted logs with request/correlation ID, internal user ID, route, status, workflow stage, safe error code, and duration.
- Prometheus metrics for API request count/error rate/latency, ingestion outcomes/duration, retrieval/reranking/generation latency, no-answer rate, citation validation failures, model availability, and resource health.
- Liveness and readiness endpoints; readiness checks database and Ollama. Metrics endpoint is not public.
- Alerts/thresholds are configured only after baseline measurements; do not invent SLOs before load testing.
- Define backup/restore, retention, deletion, and incident response procedures.

## Acceptance criteria for these additions

- User A cannot list, retrieve, query, download, cite, edit, or delete User B's private documents or conversations.
- Shared Viewer and Editor permissions behave exactly as specified; revoked access takes effect immediately.
- Every DB schema change is represented by an Alembic migration and tested on a clean database plus an upgrade path.
- Evaluation reports are reproducible from dataset/config/model versions and include RAGAS plus deterministic metrics.
- Logs and metrics contain no raw medical content, credentials, or patient identifiers.
