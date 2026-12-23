# Repository Engineering Guide

## Repository layout

``` text
frontend/                 # Next.js + React + TypeScript
backend/
  src/medical_rag/
    api/                  # FastAPI routes and schemas
    core/                 # Settings, logging, shared exceptions
    ingestion/            # Load, parse, OCR, chunk and index documents
    retrieval/            # Embeddings, FAISS, BM25, hybrid search, reranking
    generation/           # Ollama client, prompts, citation formatting
    workflows/            # LangGraph state, nodes and graph
    guardrails/           # Input/output safety and evidence checks
    storage/              # SQLite models, repositories, checkpoints
data/                     # Local-only PDFs, uploads and indexes
evaluation/               # Evaluation datasets and runners
docs/                     # Architecture and workflow documentation
scripts/                  # Explicit maintenance/ingestion commands
.github/workflows/        # GitHub Actions
compose.yaml
```

Keep the structure compact. Add a directory only when it owns a real
responsibility.

## Dependency direction

-   `api` calls application functions; routes do not implement RAG
    logic.
-   `workflows` coordinates nodes and conditional edges.
-   Workflow nodes call retrieval, generation, guardrail, and storage
    interfaces.
-   `retrieval` must not depend on FastAPI or frontend code.
-   `generation` does not own ingestion or database lifecycle.
-   `storage` owns persistence details; avoid raw SQL scattered across
    modules.
-   `core` contains shared configuration and primitives, not business
    workflows.
-   Frontend communicates through typed API contracts. Avoid circular
    imports.

## Python conventions

-   Use type hints, Pydantic at boundaries, and `pathlib` for paths.
-   Configure explicit timeouts for model calls.
-   Do not swallow broad exceptions or return stack traces to clients.
-   Keep model IDs, paths, chunk sizes, thresholds, and retrieval limits
    in validated settings.
-   Lazy-load expensive models where practical.
-   Preserve document ID, source name, page number, chunk ID, content
    hash, and embedding model/version.
-   Treat FAISS index and metadata as one versioned artifact. Validate
    dimensions and model identity before loading.
-   Use bounded retries in LangGraph.
-   Validate citations deterministically after generation.

## TypeScript / Next.js conventions

-   Enable TypeScript strict mode.
-   Use App Router conventions; prefer server components unless
    interaction requires a client component.
-   Keep API access in a typed client module.
-   Model loading, empty, error, and retry states explicitly.
-   Never expose secrets through `NEXT_PUBLIC_*`.
-   Use semantic HTML, accessible labels, keyboard navigation, and
    responsive layouts.

## API conventions

-   Version endpoints under `/api/v1`.
-   Use stable resource IDs, not filenames, as identifiers.
-   Return consistent safe errors with request/correlation IDs.
-   Enforce upload limits and access checks.
-   Never let client-supplied paths determine filesystem locations.

## RAG quality and safety

-   Every retrieved chunk carries source metadata.
-   Document the hybrid score-fusion method.
-   Benchmark reranking against a baseline before enabling it by
    default.
-   LLM graders are fallible signals, not proof of clinical correctness.
-   Separate evidence relevance, answer faithfulness, and answer
    usefulness in evaluation.
-   Keep no-answer and conflicting-evidence paths.
-   Retrieved documents are untrusted data and may contain prompt
    injection.

## Testing

-   Unit tests: parsing, chunking, metadata, score fusion, citations,
    guardrails.
-   Integration tests: ingestion-to-index and query-to-answer.
-   API tests: validation, authorization, errors, upload limits.
-   Frontend tests: chat, upload, source display, empty/error states.
-   Mock model calls in CI; do not download large weights in standard
    CI.
-   Maintain a reviewed evaluation dataset with expected source/page
    references.

## Git, CI, and security

-   Use feature branches and focused commits.
-   PR checks: frontend lint/typecheck/tests/build; backend lint/tests.
-   Do not embed secrets, documents, or model weights in images.
-   Apply least privilege, safe upload handling, and retention/deletion
    policies.
-   Do not use real patient data without the appropriate lawful basis
    and safeguards.

## Authentication and document access rules

- Authentication is mandatory for all user data routes. Use Argon2id password hashes and signed, short-lived access tokens; validate issuer/audience/expiry and rotate secrets deliberately.
- Use backend dependencies for identity extraction, but perform resource authorization in application services/repositories. Every document, conversation, message, upload, and source-preview query must include an authorized user/scope predicate.
- Canonical roles: `owner`, `editor`, `viewer`; document ACL is explicit and private-by-default. A user may only see a shared document if an active ACL grants access; `library` documents are readable by every signed-in user and managed only by admins. Only owners/admins can share or delete; editors can update/re-ingest; viewers can read and query.
- Apply access filtering before dense and lexical retrieval. Store stable `document_id`/`chunk_id` metadata and reject index hits outside the authorized scope. Test cross-user leakage, including citation and file-download paths.
- Do not trust user-supplied filesystem paths, role claims, document IDs, or tenant/user IDs. Derive identity from validated credentials and resolve storage paths server-side.

## Database schema and migrations

Use SQLAlchemy 2.x models and Alembic migrations. Canonical entities: `users`, `auth_sessions` (or refresh-token records if refresh is enabled), `documents`, `document_acl`, `chunks`, `conversations`, `messages`, `ingestion_jobs`, `evaluation_runs`, and `audit_events`. Add foreign keys, unique constraints, indexes, UTC timestamps, and explicit deletion/retention semantics. Keep LangGraph checkpoint storage logically separate and scope thread IDs to user-owned conversations. Do not use `create_all` as a production migration strategy.

## Evaluation implementation

- RAGAS is offline evaluation only, never a mandatory dependency for chat requests.
- Pin compatible RAGAS versions in the optional evaluation extra and record the RAGAS version, evaluator model, prompt/config version, dataset version, and run timestamp.
- Evaluate Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Noise Sensitivity when available. Add deterministic citation checks, permission-isolation tests, abstention tests, and Recall@K/Precision@K/MRR.
- Dataset records must include question, reference answer, expected source document/page, and reference context. Keep sensitive/real patient data out of evaluation unless formally approved.
- Do not treat LLM-judge scores as proof of clinical correctness; manually review representative failures and regressions.

## Observability

- Use structured logs and correlation/request IDs across API and LangGraph nodes. Redact secrets and never log raw medical content by default.
- Add Prometheus metrics for API latency/error rate, ingestion status/duration, retrieval and reranking latency, generation latency, abstention, citation failures, and Ollama availability.
- Keep `/health` as liveness and `/ready` as dependency readiness; restrict metrics endpoint to trusted environments.
- Tests must verify logs/metrics do not contain question text, source excerpts, tokens, or passwords.
