# 🧠 AI Medical RAG System

Ask a question about your medical textbooks and get a short answer with the exact page it comes
from. Everything runs on your own computer: no API key, no cost per question, and your books
and questions stay with you.

> ⚠️ **For study and reference only.** Answers can be wrong. This is not a diagnostic or
> prescribing tool and does not replace a clinician's judgment. Do not upload patient data.

**Contents:** [Features](#-features) · [What you need](#-what-you-need) ·
[Setup on Windows](#-setup-on-windows) · [macOS and Linux](#-setup-on-macos-and-linux) ·
[Docker](#-setup-with-docker) · [Everyday use](#-everyday-use) ·
[Problems](#-if-something-does-not-work) · [How it works](#-how-it-works) ·
[Development](#-development)

---

## 🚀 Features

- **Cited answers.** Every statement links to its source, and the book page opens beside it.
- **Honest about gaps.** It says so when the books have no answer, and declines questions about
  a particular person.
- **Your own library.** Reads PDFs, including scanned ones, and shows pages it could not read.
- **Private accounts.** Each person sees only their own uploads and conversations, plus the
  shared books.

## 💻 What you need

| | |
|---|---|
| Computer | 16 GB of memory recommended. No graphics card needed. |
| Free disk space | About 6 GB, plus your books |
| Internet | Only for the setup |
| Books | Your own PDF files. None are included. |

An answer takes about 20 seconds on a four-core laptop.

---

## 🪟 Setup on Windows

Allow about 30 minutes, mostly for downloads. Type the commands into **PowerShell**: press the
Windows key, type `powershell` and press Enter.

### 1. Install the programs

Skip any you already have.

```powershell
winget install Git.Git
winget install Python.Python.3.11
winget install OpenJS.NodeJS.LTS
winget install Ollama.Ollama
winget install UB-Mannheim.TesseractOCR
```

Ollama runs the language model. Tesseract reads scanned pages.

Then stop Ollama from filling the memory with old questions:

```powershell
[Environment]::SetEnvironmentVariable('LLAMA_ARG_CACHE_RAM', '0', 'User')
```

**Now restart the computer**, so that everything is found and Ollama uses the setting.

### 2. Get the project

```powershell
git clone https://github.com/Sid0702/AI-Medical-RAG-System.git
cd AI-Medical-RAG-System
```

Stay in this folder for all the following steps.

### 3. Install the project

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,ingestion,retrieval,generation,api]"
```

```powershell
cd frontend
npm ci
npm run build
cd ..
```

### 4. Download the language model (2.5 GB)

```powershell
ollama pull qwen3:4b
```

### 5. Create the settings file

This copies the example and fills in a random secret that protects sign-ins:

```powershell
Copy-Item .env.example .env
$secret = .venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
(Get-Content .env) -replace '^JWT_SECRET_KEY=.*', "JWT_SECRET_KEY=$secret" | Set-Content .env
```

### 6. Create the database and your account

Use your own address. The second command asks for a password of at least 12 characters; nothing
appears while you type it.

```powershell
.venv\Scripts\python.exe -m alembic upgrade head
.venv\Scripts\python.exe -m medical_rag.accounts create you@example.com --admin
```

### 7. Add your books

Create a folder named `medical_pdfs` in the project and copy your PDFs into it. For a file named
`Physiology.pdf`:

```powershell
.venv\Scripts\python.exe -m medical_rag.ingestion run Physiology
.venv\Scripts\python.exe -m medical_rag.retrieval Physiology
```

The first command reads the book. The second makes it searchable, which takes about four minutes
for 1,000 pages. You can name several books at once: `Physiology Pathology`. Put quotes around
names with spaces: `"Ear Nose Throat"`.

You can also skip this step and upload PDFs in the browser later. Those are visible only to you.

### 8. Start

```powershell
.\start.cmd
```

Wait for **Ready**, open <http://127.0.0.1:3000> and sign in. Keep the PowerShell window open
while you use it. Ctrl+C stops everything.

---

## 🍎 Setup on macOS and Linux

These steps have not been tried on a complete system yet, though the automatic tests run on
Linux. Install Git, Python 3.11, Node.js 24 or newer, [Ollama](https://ollama.com/download) and
Tesseract (`brew install tesseract` or `sudo apt install tesseract-ocr`). Then:

```bash
git clone https://github.com/Sid0702/AI-Medical-RAG-System.git
cd AI-Medical-RAG-System
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ingestion,retrieval,generation,api]"
(cd frontend && npm ci && npm run build)
ollama pull qwen3:4b
cp .env.example .env
```

In `.env`, set `TESSERACT_CMD=tesseract` and give `JWT_SECRET_KEY` a value of at least 32
random characters. Start Ollama with `LLAMA_ARG_CACHE_RAM=0` in its environment to limit its
memory use. Continue with:

```bash
alembic upgrade head
python -m medical_rag.accounts create you@example.com --admin
mkdir -p medical_pdfs        # copy your PDFs here
python -m medical_rag.ingestion run Physiology
python -m medical_rag.retrieval Physiology
```

Start the two parts in separate terminals and open <http://127.0.0.1:3000>:

```bash
source .venv/bin/activate && python -m medical_rag.api
```

```bash
cd frontend && npm start
```

## 🐳 Setup with Docker

Allow 8 GB of memory for the containers and about 10 GB of disk space. The images are built and
started by the automatic tests, but the complete system with the language model has not been
tried in Docker yet.

Copy `.env.example` to `.env`, set `JWT_SECRET_KEY`, and put your PDFs in `medical_pdfs`. Then:

```bash
docker compose up --build --detach
docker compose exec ollama ollama pull qwen3:4b
docker compose exec backend python -m medical_rag.accounts create you@example.com --admin
docker compose stop backend
docker compose run --rm backend python -m medical_rag.ingestion run Physiology
docker compose run --rm backend python -m medical_rag.retrieval Physiology
docker compose start backend
```

Open <http://127.0.0.1:3000>. `docker compose down` stops it. Adding `--volumes` also deletes all
accounts, uploads and conversations.

---

## 📖 Everyday use

- **Start:** run `start.cmd`, or double-click it.
- **Ask** one thing at a time and name the drug or disease every time. Earlier questions are not
  taken into account.
- **Check the source.** Select a number beside a statement to see the book's text and the page.
- **Add a shared book:** stop the application, then repeat step 7.
- **Add people:** sign in as administrator and open *People*.
- **Forgotten password:**
  `.venv\Scripts\python.exe -m medical_rag.accounts reset-password you@example.com`
- **Update:** stop the application, then run:

  ```powershell
  git pull
  .venv\Scripts\python.exe -m pip install -e ".[dev,ingestion,retrieval,generation,api]"
  cd frontend; npm ci; npm run build; cd ..
  ```

- **Back up:** stop the application and copy the `data` folder.

## 🔧 If something does not work

| What you see | What to do |
|---|---|
| `py`, `npm` or `ollama` is not recognized | Restart the computer after installing the programs |
| "The language model is not running" | Start Ollama from the Start menu. Check that `ollama list` shows `qwen3:4b`. |
| "Port 8000 is in use" | The application is already running in another window |
| "The interface is not built yet" | Repeat the second part of step 3 |
| "The library does not mention: ..." | The word is in none of your searchable books. Check the spelling, or add a book. |
| "Not found in medical_pdfs" | Use the file name without `.pdf`, exactly as it is written |
| "Tesseract not found" | Set `TESSERACT_CMD` in `.env` to the full path of `tesseract.exe` |
| Signed out at every restart | `JWT_SECRET_KEY` in `.env` is empty. Repeat step 5. |
| The computer becomes very slow | Check the `LLAMA_ARG_CACHE_RAM` setting in step 1, and close other programs |
| Too many failed sign-ins | Wait 15 minutes |

---

## 🔍 How it works

1. Rules decline questions that ask for advice about a particular person.
2. Search by meaning and by keyword runs over the documents you may read. Both results are
   combined, and a second model puts the best three passages first.
3. A question about something no document mentions is declined.
4. The local model writes statements and names the passage behind each one.
5. Code checks the result: sources must exist, figures must appear in them, and wording that is
   not in them is dropped.

| Part | Technology |
|---|---|
| Interface | Next.js, React, TypeScript, Tailwind CSS |
| API | Python, FastAPI, SQLite |
| Language model | Qwen3 4B through Ollama |
| Search | FAISS with `all-MiniLM-L6-v2`, SQLite full-text search, `ms-marco-MiniLM-L6-v2` reranker |
| PDFs | PyMuPDF, and Tesseract for scans |

**Quality:** `evaluation/` holds 84 questions and the scripts to measure search and answers. With
four books, a correct page is among the first three results for 67 of 68 questions. Of 32 answers
to questions kept aside, 27 were judged right, by an AI and not by a clinician. The
[implementation plan](docs/IMPLEMENTATION_PLAN.md) has the details and known limits.

**Security:** passwords are hashed with Argon2id, sessions end after 12 hours, and logs never
contain questions, answers or document text. The application can be reached from your computer
only. Before others use it over a network, put HTTPS in front and set `APP_ENV=production`.

## 🧪 Development

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check backend evaluation
.venv\Scripts\mypy.exe backend/src
cd frontend; npm test; npm run lint; npm run typecheck
```

`npm run dev` starts the interface with live reload; start the API separately with
`python -m medical_rag.api`.

| Folder | Content |
|---|---|
| `backend/src/medical_rag` | API, accounts, reading PDFs, search, answers |
| `frontend/src` | Interface |
| `evaluation` | Test questions and measurements |
| `docs` | Plan and results |
| `data` | Database, uploads and search index. Never committed. |

Never commit `.env`, PDFs, `data/` or model files. `PRODUCT.md`, `ARCHITECTURE.md` and `DESIGN.md`
describe the target; where they differ from what is built, the plan in `docs` is right.

The earlier version, built with Streamlit and Google Gemini, is still in `streamlit_app.py`,
`rag_pipeline.py`, `config.py` and `requirements.txt`. The new application does not use them.

---

## 📌 License

This project is licensed under the MIT License.

## 🙌 Acknowledgements

[Ollama](https://ollama.com) · [Qwen](https://github.com/QwenLM/Qwen3) ·
[Sentence Transformers](https://www.sbert.net) · [FAISS](https://github.com/facebookresearch/faiss) ·
[PyMuPDF](https://pymupdf.readthedocs.io) · [Tesseract](https://github.com/tesseract-ocr/tesseract) ·
[FastAPI](https://fastapi.tiangolo.com) · [Next.js](https://nextjs.org)
