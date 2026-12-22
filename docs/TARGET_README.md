# AI Medical RAG System

Ask questions about medical textbooks and get short answers with the page they come from. It
runs entirely on your own computer.

> **For study and reference only.** Answers can be wrong. This is not a diagnostic or
> prescribing tool and does not replace a clinician's judgment. Do not upload patient data.

## What it does

- Answers only from the books in the library and from your own uploads. Every statement links
  to its source, and the page itself opens beside the answer.
- Says so when the books have no answer, and declines questions about a particular person.
- Reads PDFs, including scanned ones, and shows which pages it could not read.
- Each person signs in and sees only their own uploads and conversations, plus shared books.

An answer takes about 20 seconds on a four-core laptop without a graphics card.

## Set up on Windows

You need Python 3.11, Node.js 24 or newer, [Ollama](https://ollama.com) and
[Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) for scanned pages.

1. Install the packages and build the interface:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install -e ".[dev,ingestion,retrieval,generation,api]"
   cd frontend; npm ci; npm run build; cd ..
   ```

2. Get the language model, and stop Ollama from filling the memory with old prompts. Restart
   Ollama afterwards:

   ```powershell
   ollama pull qwen3:4b
   [Environment]::SetEnvironmentVariable('LLAMA_ARG_CACHE_RAM', '0', 'User')
   ```

3. Copy `.env.example` to `.env` and set `JWT_SECRET_KEY`. The file says how to make one.

4. Create the database and your account. It asks for a password:

   ```powershell
   .venv\Scripts\python.exe -m alembic upgrade head
   .venv\Scripts\python.exe -m medical_rag.accounts create you@example.org --admin
   ```

5. Put textbooks in `medical_pdfs` and add them to the shared library. The first command reads
   them, the second makes them searchable (about four minutes for a 1,000-page book):

   ```powershell
   .venv\Scripts\python.exe -m medical_rag.ingestion run Physiology Pathology
   .venv\Scripts\python.exe -m medical_rag.retrieval Physiology Pathology
   ```

## Start

Run `start.cmd`, open <http://127.0.0.1:3000> and sign in. Ctrl+C stops everything.

The first start downloads the two search models, about 180 MB. Stop the application before
using the `ingestion` or `retrieval` commands.

## Or with Docker

Allow 8 GB of memory for the containers and about 10 GB of disk space.

```bash
cp .env.example .env    # then set JWT_SECRET_KEY
docker compose up --build --detach
docker compose exec ollama ollama pull qwen3:4b
docker compose exec backend python -m medical_rag.accounts create you@example.org --admin
docker compose run --rm backend python -m medical_rag.ingestion run Physiology
docker compose stop backend
docker compose run --rm backend python -m medical_rag.retrieval Physiology
docker compose start backend
```

`docker compose down` stops it. Adding `--volumes` also deletes all accounts, uploads and
conversations.

## How an answer is made

1. Rules decline questions that ask for advice about a particular person.
2. Search by meaning (FAISS) and by keyword (SQLite FTS5) runs over the documents this person
   may read. Both results are combined, and a second model puts the best three passages first.
3. A question about something no document mentions is declined.
4. The local model writes statements and names the passage behind each one.
5. Code checks the result: sources must exist, figures must appear in them, and wording that
   is not in them is dropped.

## Quality

`evaluation/` holds 84 questions and the scripts to measure search and answers. With four books,
a correct page is among the first three results for 67 of 68 questions. Of 32 answers to
questions kept aside, 27 were judged right, by Claude and not by a clinician. Details and known
limits are in [the implementation plan](IMPLEMENTATION_PLAN.md).

## Development

```powershell
.venv\Scripts\python.exe -m pytest          # also: ruff check, ruff format --check, mypy backend/src
cd frontend; npm test; npm run lint; npm run typecheck
npm run dev                                 # interface with live reload; start the API separately
```

| Folder | Content |
|---|---|
| `backend/src/medical_rag` | API, accounts, ingestion, search, answers |
| `frontend/src` | Next.js interface |
| `evaluation` | Test questions and measurements |
| `data` | Database, uploads and indexes. Never committed. |

`PRODUCT.md`, `ARCHITECTURE.md` and `DESIGN.md` describe the target. Where they differ from
what is built, the implementation plan is right.

## Security

- Passwords are hashed with Argon2id. Sessions use an HttpOnly cookie and end after 12 hours.
- The application listens on this computer only. Before anyone else uses it, put HTTPS in
  front and set `APP_ENV=production`.
- Logs never contain questions, answers or document text.
- Do not commit `.env`, PDFs, `data/` or model files.
