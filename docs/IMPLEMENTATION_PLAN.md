# Implementation Plan

Status: approved. Phases 0 and 1 are complete except for the first CI run, which needs a push.
Phase 2 is built and waiting for the question review.
Phases 3, 4 and 5 are built and measured.
Phase 6 is built and tried on this laptop; the Docker images wait for the first CI run.
Phase 1 is complete for the 15 books with usable text; the 5 OCR books are still to run.

This plan delivers the system described in `PRODUCT.md`, `ARCHITECTURE.md` and
`DESIGN.md` in a different order: document quality and retrieval first, platform
features after. Each phase ends in something that works and can be checked.

## Assumptions to confirm

| # | Assumption | If it is wrong |
|---|---|---|
| A1 | This is a portfolio / personal study project, not a service for real users yet | Phase 5 and book licensing move earlier |
| A2 | Everything runs locally by default; the LLM sits behind an interface so a hosted model can be added later | A hosted model is an explicit decision, because questions and book passages would leave the machine |
| A3 | Development happens on the current laptop (4-core i7-1165G7, 16 GB RAM, no NVIDIA GPU) | A GPU machine makes BGE-M3 and the reranker practical from Phase 3 |

## Phase 0: Setup and document corrections

**Work**
- Bring the 8 planning files into the repository, with these corrections:
  - Login: state one position. This plan puts it in Phase 5.
  - Add a `visibility` field to `documents`: `private` or `library`. Library books
    are readable by every signed-in user; only admins can add them.
  - Dosing: quoting what a cited textbook says is allowed; advice for a specific
    patient is refused.
  - Add `version` to `chunks`, which its uniqueness rule already refers to.
  - Remove feedback from the persistence list, or define a table for it.
  - `compose.yaml`: add a volume for the embedding model cache, pass
    `NEXT_PUBLIC_API_BASE_URL` as a build argument, pin the Ollama version.
- Create `.env.example`, the `backend/src/medical_rag/` layout and `pyproject.toml`.
- Create a new Python 3.11+ environment (the current `venv` is 3.10).
- Install Tesseract and Ollama. Keep model files on D:, since C: has about 6 GB free
  (`HF_HOME`, `OLLAMA_MODELS`).
- Add a basic GitHub Actions check: Ruff and Pytest.

**Done when** an empty test suite passes locally and in CI, and `ollama run` answers
a prompt. Record its real tokens-per-second figure, which decides the model size in Phase 3.

### Phase 0 results (22 December 2026)

Local checks pass: Ruff, mypy and 7 tests. Measured on the development laptop:

| Item | Result |
|---|---|
| `qwen3:4b` output speed | 7.6 to 8.8 tokens/s, CPU only |
| `qwen3:4b` reading speed | 53 to 62 tokens/s |
| One cited answer from 5 passages (1,245 prompt tokens, 156 output) | 43 s |
| Free RAM with the model loaded (4,096-token context) | 2.6 GB |
| Tesseract at 300 dpi | 1.4 to 5.0 s per page (one page each from 4 books) |

What this means for later phases:
- **Always request structured output.** This `qwen3:4b` build ignores `think: false` and
  writes its reasoning into the answer. A JSON schema stopped that in the one case tested.
  `qwen3:4b-instruct` (2.5 GB) is the alternative to compare in Phase 3.
- **One LLM call per question stays the rule.** Reading 5 passages alone takes about 20 s.
- **OCR is affordable.** At about 3 s per page, the 3,285 pages need roughly 3 hours,
  less if pages run in parallel.
- **Memory is tight.** Do not load the LLM while indexing.

Installed: Tesseract 5.4.0 in `C:\Program Files\Tesseract-OCR` (not on PATH), Ollama 0.40.25 in
`D:\Ollama`, models under `D:\AI_Models`.

The Streamlit app stays in place until Phase 6 replaces it.

## Phase 1: Document ingestion

**Starting books:** Medical Encyclopedia, Physiology, Pharmacology, Pathology. All four
have good extractable text.

**Work**
- Extract text page by page, keeping both the PDF page and the printed page number
  where it can be found.
- Clean repeated headers, footers, watermarks and hyphenated line breaks.
- Chunk with overlap. A chunk may cross pages, but must record `page_start` and `page_end`.
- Give every page a quality result: `ok`, `needs_ocr` or `unreadable`. Check for:
  - too little text (Microbiology, Preventive & Social Medicine, Psychiatry)
  - damaged text: missing letters or many single-letter words (Obstetrics, Gynecology)
- Run OCR on `needs_ocr` pages and check the result again. Never index `unreadable` pages.
- Store documents, chunks and ingestion jobs in SQLite through SQLAlchemy and Alembic.
- Make ingestion resumable, so an interrupted run does not start again.
- Print a report per book: pages, pages sent to OCR, pages rejected, chunks.

**Then, book by book**
1. The remaining books with clean text.
2. The 3 scanned books (1,676 pages).
3. Obstetrics and Gynecology (1,609 pages).

Dermatology is a 19-page syllabus and Gynecology is a question bank. Replace them, or
label them clearly.

**Done when** for the four starting books, 20 randomly chosen chunks per book match the
page they cite, and the quality check flags all five problem books.

### Phase 1 results (22 December 2026)

```powershell
.venv\Scripts\python.exe -m alembic upgrade head
.venv\Scripts\python.exe -m medical_rag.ingestion check            # grade pages, save nothing
.venv\Scripts\python.exe -m medical_rag.ingestion run Physiology   # no name = every book
```

- 15 books processed: 14,785 pages, 74,149 chunks.
- Every chunk without OCR text was compared with the raw text of the pages it cites. None
  cites a wrong page.
- 16 printed page numbers from the four starting books were checked by eye; all correct.
- The quality check flags all five problem books and none of the others.

Not processed yet:

| Book | Pages for OCR | Note |
|---|---|---|
| Obstetrics | 1,259 | Font loses letters |
| Preventive & Social Medicine | 941 | Scan |
| Microbiology | 557 | Scan; another 112 pages say only "Hidden page", so their content is missing |
| Gynecology | 346 | Font loses letters; a question bank |
| Psychiatry | 62 | Blurry scan; only 62 pages, with gaps in the printed numbering |
| Dermatology | 0 | Left out: a syllabus, not a textbook |

Known limits:
- Biochemistry, Ophthalmology and most of Pediatrics have no usable printed page numbers,
  so their citations use the PDF page.
- Labels inside diagrams become short, low-value text. Phase 2 will show if they hurt search.
- Forensic Medicine, Pediatrics and page 979 of Pharmacology contain scattered errors from
  OCR done before we received them ("grow1h"). Check doses in these against the page image.
- Only powers of ten keep their superscript (`10^6`). Other superscripts are flattened.

## Phase 2: Test set and baseline

**Work**
- Write 50 to 100 questions with a reference answer and expected book and page:
  - mostly direct questions across the four books
  - some exact terms, such as drug names and abbreviations
  - about 15 that the library cannot answer, or that ask for personal medical advice
- Split them: one part for tuning, one part kept aside for final checks.
- Build a runner that reports Recall@K, Precision@K, MRR and latency.
- Record the baseline: today's `all-MiniLM-L6-v2` dense search on the new chunks.

**Done when** one command reproduces the baseline report. You should review the
questions and expected pages yourself, since every later decision rests on them.

### Phase 2 results (22 December 2026)

Built, and waiting for the user's review of the questions
([`evaluation/REVIEW_library_v1.md`](../evaluation/REVIEW_library_v1.md)).

```
python -m medical_rag.retrieval Medical_Encyclopedia Physiology Pharmacology Pathology
python evaluation/run_retrieval.py --mode dense
```

The first command builds the index (22,776 chunks, about 17 minutes). The second writes the
report. Two runs gave identical scores.

**Test set:** 84 questions, 68 answerable and 16 to decline (8 outside the four books, 3
off-topic, 5 asking for personal advice). 45 are for tuning and 39 are held aside.

| Baseline: MiniLM dense search | Questions | Recall@1 | Recall@5 | Recall@10 | Precision@5 | MRR@10 |
|---|---|---|---|---|---|---|
| All answerable | 68 | 0.66 | 0.93 | 0.96 | 0.44 | 0.78 |
| Tuning | 36 | 0.69 | 0.92 | 0.94 | 0.44 | 0.80 |
| Held aside | 32 | 0.62 | 0.94 | 0.97 | 0.43 | 0.75 |

Search takes about 13 ms per question. Pathology is weakest (Recall@5 0.83).

**Findings for Phase 3**
- Three questions have no correct page in the top 10: cradle cap, constrictive fibrous
  pericarditis and Cowdry type A bodies. All hinge on a rare term, which BM25 should help.
- A similarity cutoff alone cannot decide when to decline. The highest-scoring question to
  decline scores 0.62, and 12 of 68 answerable questions score no higher than that.
  Personal-advice questions need their own check.

**Limits**
- Claude wrote the questions from sampled passages, so they are probably easier than real ones.
- With 68 questions, one question moves recall by about 1.5 points. Small gains are not proof.
- Correct pages were found by keyword and MiniLM search. When a new method returns an
  unlisted page, judge it before counting it as a miss.

## Phase 3: Retrieval and answers

**Work, measured one change at a time against the baseline**
1. Add BM25 and combine it with dense search using Reciprocal Rank Fusion.
2. Compare a small embedding model (for example `BAAI/bge-small-en-v1.5`) with MiniLM.
3. Try a small reranker on about 10 candidates.
4. Try BGE-M3 and `bge-reranker-v2-m3` on one book only. For scale: a model of that size
   took 0.84 s per passage here, or about 17 hours for the library and 17 seconds to
   rerank 20 passages.
5. Set the relevance cutoff from the unanswerable questions.

**Answering**
- One LLM call per question, through a `generation` interface backed by Ollama.
- The model cites short chunk labels. Code checks every label against the retrieved
  chunks and fills in the book and page itself.
- An invalid citation allows one retry, then a safe failure.
- Weak evidence returns "insufficient evidence" without calling the LLM.
- Personal diagnosis, treatment and dosing requests are refused.

**Done when** retrieval beats the baseline on the held-aside questions, every returned
citation resolves to a real page, and refusal results and latency are reported. Slower
options are kept only if the gain is clear.

### Phase 3 results (22 December 2026)

```
python evaluation/run_retrieval.py                 # combined search
python evaluation/run_answers.py --split tune      # about 20 minutes
python -m medical_rag.generation "What is cradle cap?"
```

**Search** (MiniLM alone, then with BM25 combined)

| Questions | Recall@1 | Recall@5 | Precision@5 | MRR@10 | Time |
|---|---|---|---|---|---|
| All 68 | 0.66 → 0.74 | 0.93 → 0.97 | 0.44 → 0.49 | 0.78 → 0.84 | 13 → 22 ms |
| Held aside, 32 | 0.62 → 0.69 | 0.94 → 0.97 | 0.43 → 0.46 | 0.75 → 0.81 | |

- BM25 uses SQLite's built-in FTS5, so `rank-bm25` is no longer needed.
- The fusion constant is 5 instead of the usual 60, chosen on the tuning questions. With 60,
  exact matches of rare terms were buried. Held-aside scores with 60 had been seen by then.

**First answers** (`qwen3:4b`, five passages, no reranker, held-aside questions)
- All 32 answerable questions were answered and 31 cite a listed page. Claude read each one:
  26 are right, 5 are incomplete or partly unsupported (q005, q018, q045, q054, q065) and
  1 is wrong (q068). On the tuning questions q027 and q051 were wrong and q013 was declined.
- All 7 questions to decline were declined before the model was called.
- Median time is 34 s, nearly all of it in the model.

**How a question is declined, in order**
1. Rules for personal advice (`generation/safety.py`).
2. A topic word that appears nowhere in the indexed books. Without this the model wrote
   "semaglutide" into a sentence about its drug class and cited the page.
3. Low similarity and no chunk holding every topic word.
4. The model itself. In a separate probe it declined 7 of 7 questions whose words are in the
   books but whose answers are not.

**How an answer is checked:** each statement needs a source that was retrieved, and each figure
written in digits must appear in its cited passages. One retry, then a safe failure.

**Limits**
- The checks cannot tell whether a fact is attached to the right thing. All wrong answers cite
  a correct page and misread it, so the interface must show the cited passage next to the
  answer.
- The personal-advice rules were written knowing the test questions. The probe then found a
  gap ("a 62 kg man ... which dose is right for him"), now closed. Expect others.
- The unknown-word rule also declines misspelled words. It names the word so the user can fix it.

**Small-model comparison**, chosen on the tuning questions

| Tuning, 36 questions | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| MiniLM + BM25 | 0.78 | 0.92 | 0.97 | 0.86 |
| MiniLM + BM25 + reranker (**chosen**) | 0.78 | 1.00 | 1.00 | 0.88 |
| bge-small + BM25 | 0.78 | 0.97 | 0.97 | 0.86 |
| bge-small + BM25 + reranker | 0.86 | 0.97 | 0.97 | 0.91 |

- Held aside, the reranker moved Recall@1 from 0.69 to 0.78 and Recall@3 from 0.91 to 0.97.
  It adds about 0.9 s.
- bge-small differs by one to three questions and took 33 minutes to index instead of 17, so
  MiniLM stays.
- With reranking, three passages replace five. Median answer time fell from 34 s to about 20 s.
- Held aside: 31 of 32 answered. Claude judged 27 right, 3 incomplete (q005, q008, q049),
  1 wrong (q068) and 1 wrongly declined (q054). That is about the same quality as before, so
  the gain is mostly speed. On the tuning questions the earlier wrong answers (q027, q051)
  became right. Five passages with the reranker were not measured.
- The held-aside run was split in two by a memory failure, and the denial check below was
  added after it. That check first rejected two good answers (q015, q028), found in Phase 4.

**Two more problems found and fixed**
- *Silence reported as "no"*: "Does acarbose cause hair loss?" gave "does not", with a
  citation, though the book never mentions hair. A prompt rule had no effect. Code now drops a
  denial when the cited passages do not mention what is denied. Six such questions are now
  declined and three genuine denials are kept.
- *Memory*: Ollama's engine keeps up to 8 GB of past prompts in memory and filled this 16 GB
  laptop. Start Ollama with `LLAMA_ARG_CACHE_RAM=0`. The model then stays at 3.1 GB and is no
  slower. This is a setting of the Ollama server, not of this project.

**Decisions**
- No query rewriting, and so no LangGraph for now: search missed the page in the top 5 for
  only 2 of 68 questions.
- BGE-M3 and its reranker are not worth trying on this laptop: they cost hours, and search is
  no longer the weak part.
- The reranker is `cross-encoder/ms-marco-MiniLM-L6-v2` (91 MB, Apache 2.0). Clear
  `RERANKER_MODEL` to turn it off.

## Phase 4: Backend API

**Work**
- FastAPI under `/api/v1`: chat, documents, conversations, health, ready.
- Save conversations and messages in SQLite.
- Background ingestion with status; upload checks for size, type and readability;
  generated storage names.
- Safe error messages with request IDs. Logs never contain questions or book text.
- Stream answers, since local generation is slow.
- LangGraph: add it here only if Phase 3 showed that rewriting a weak query and searching
  again improves results. Otherwise plain functions are enough. The architecture document
  should record whichever is chosen.

**Done when** the full upload, index, ask and cite path passes as an integration test with
a small PDF and a mocked LLM. Until Phase 5 the API listens on localhost only.

### Phase 4 results (23 December 2026)

```
alembic upgrade head
python -m medical_rag.retrieval Medical_Encyclopedia Physiology Pharmacology Pathology
python -m medical_rag.api        # http://127.0.0.1:8000/docs
```

An integration test covers upload, index, ask, cite and delete with a small PDF and a mocked
model. The same path was run with the real model and a 62-page scan:

| Step | Measured |
|---|---|
| API ready after start | 6 s |
| Scan of 62 pages, from upload to searchable | 47 s, while a question was answered |
| Upload cut off by stopping the API | continued at the next start, reusing finished pages |
| Delete a document | 1 s; file, text, OCR results and index entries are gone |

**Choices**
- *Streaming* reports progress, then sends the whole answer. The model spends most of its time
  reading, and unchecked text should not be shown.
- *Adding a book* embeds only that book. Before, any change meant 17 minutes for all of them.
- *Each question stands alone.* Earlier messages are saved but not given to the model, so
  "and its side effects?" does not work yet.
- *Deleting is final*: rows and files are removed, not marked. Old answers keep the page
  reference of a deleted document but not its text. Library books cannot be deleted here.
- *No login yet*, so the API listens on this computer only and refuses calls from other
  websites.
- *Logs* hold a request ID, route, status and duration. A test checks that questions and
  exception texts stay out.

**Problem found and fixed: definitions from memory.** Asked about delusions of grandeur, the
model wrote its own definition and cited a page that only names the term. Code now drops a
statement when three or more of its new words, and at least a third of them, are in none of
its cited passages. Comparing answers before and after showed no good one lost to it.

**An earlier check was too strict.** The Phase 3 rule against false denials also hit good
answers that repeat a "cannot" from the question (q015 and q028, both held aside). It now
applies to yes/no questions only. The service counts dropped statements, so this shows up in
reports and logs.

**Quality after these changes:** all 36 answerable tuning questions are answered from a listed
page. Of the 32 held aside, 31 are answered and q054 is declined; q015 and q028 were run again
after the fix. All 16 questions to decline are declined. Answers vary a little between runs,
even with fixed settings, so a difference of one or two questions means nothing.

**Limits**
- The index is loaded once. Stop the API before running the `ingestion` or `retrieval`
  commands.
- Stopping the API while a large book is being embedded can take a few minutes.
- A file's fingerprint is unique across the whole library. Phase 5 must stop one user from
  learning that another has the same file.

## Phase 5: Users and private documents

**Work**
- Sign in and out, Argon2id password hashes, short-lived tokens in HttpOnly cookies with
  CSRF protection. An admin creates accounts.
- Every document and conversation query is limited to the signed-in user plus library books.
- The allowed document list is applied inside both FAISS and BM25 search, then checked again
  before citations or page views are returned.
- Deleting a document removes its file, chunks and index entries.

**Done when** tests prove user A cannot list, search, cite, open or delete user B's
documents or conversations.

### Phase 5 results (23 December 2026)

```
alembic upgrade head
python -m medical_rag.accounts create you@example.org --admin   # asks for a password
python -m medical_rag.api
```

Tests with two users and an administrator show that nobody can list, open, search, cite,
continue or delete what belongs to someone else. To check the tests, 11 protections were
broken on purpose one at a time. Ten were noticed; the eleventh now has its own test. The same
was tried by hand with the real models. Search quality is unchanged.

**How it works**
- Every search takes the list of documents the user may read. FAISS and BM25 only look at
  those, and passages are checked again when they are loaded.
- The reply "the library does not mention: X" uses the same list. Otherwise it would reveal
  which words appear in other people's files.
- A file that someone else already uploaded is accepted like any new file.
- Every route needs a sign-in unless it is on the short public list. A test walks through all
  of them.
- Five wrong passwords block that address for 15 minutes.
- Sign-ins, uploads, deletions and account changes are kept in `audit_events` with IDs only.

**Migrations:** SQLite changes a table by replacing it. With foreign keys on, that deletes all
rows that refer to it, here every chunk. Migrations now run with foreign keys off, check them
afterwards, and have a test for this.

**Limits**
- Set `JWT_SECRET_KEY` in `.env`. Without it everyone is signed out when the API restarts.
- Anyone who knows an address can block its sign-in for 15 minutes at a time.
- Keyword ranking uses word counts from all documents. This can shift the order of a person's
  own results slightly but shows nothing about other files.
- Accounts can be disabled but not deleted. Library books are managed on the command line.

## Phase 6: Next.js interface and Docker

**Work**
- Sign-in, chat, document library and a source panel that opens the cited page.
- Clear states for loading, no evidence, failed ingestion and expired session.
- Dockerfiles and the corrected `compose.yaml`; frontend checks in CI.
- Remove the Streamlit app and old indexes once the new interface covers what they do.

**Done when** a new user can follow the README, start the system, sign in, ask a question
and open the cited page.

### Phase 6 results (23 December 2026)

Start with `start.cmd` and open http://127.0.0.1:3000. Set-up steps are in
[`TARGET_README.md`](TARGET_README.md).

- *Pages:* sign-in, questions with saved conversations, documents, account, and people (for
  administrators). A citation opens the book's text beside the page image.
- *Checked in a browser* against the real books and model: sign-in, a cited answer, a declined
  personal question, an unknown word, uploads, deletion, sign-out, phone size and dark mode.
- *Tests:* 24 for the interface, 184 for the backend.
- *One address:* the browser talks only to the web server, which passes API calls on. The
  session cookie stays on one address and scripts cannot read it.
- *Pages of a PDF* are drawn by a separate program, because uploads are untrusted.

**Found while trying it**
- Next.js cut uploads off at 10 MB without an error, and most textbooks are larger. The limit
  is now above the API's own. A 226 MB file takes one second and about 300 MB of memory.
- The search models contacted Hugging Face at every start. They now load from disk and go
  online only when a model is missing.

**Not done**
- The Docker images have never been built: Docker does not fit on this laptop. CI builds them,
  runs the migrations inside the backend image and opens the sign-in page of the frontend.
- The Streamlit app, its indexes and requirements are still here. The new interface covers
  what they do except that it searches four books so far.

## Phase 7: Optional extras

Take these one at a time, and only when there is a reason:
- Sharing with viewer and editor roles, plus audit records
- RAGAS evaluation. Its LLM judge will be slow on this laptop, so use small samples.
- Prometheus metrics
- Admin and evaluation screens

## Rules for every phase
- Tests and documentation ship with the change. CI mocks model calls.
- PDFs, indexes, databases, model files and `.env` never enter Git.
- Several PDFs are commercial textbooks. They stay on this machine; any public demo uses
  openly licensed books.
- Old code and indexes are removed only after their replacement works and you agree.

## Main risks

| Risk | Response |
|---|---|
| OCR misreads drug names or numbers | Mark OCR-sourced citations, spot-check pages, show the page image next to the answer |
| The local LLM is too slow or too weak | Measure in Phase 0; use a smaller model, or decide on a hosted one |
| 16 GB RAM is tight for all models plus Docker | Load models only when needed; run directly on Windows until Phase 6 |
| Textbook editions are out of date | Show the book and edition with every citation |
| Scope grows again | Do not start a phase before the previous "done when" is met |
