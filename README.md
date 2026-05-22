# 🤖 AI Code Review Agent

An autonomous AI-powered code review pipeline that clones GitHub repositories, analyzes Python source files using Abstract Syntax Trees, and generates confidence-rated review comments via a Streamlit dashboard.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

---

## ✨ Key Features

- **Agentic pipeline** — clone → parse → chunk → review → dashboard, fully automated
- **AST-powered analysis** — extracts functions, classes, imports, cyclomatic complexity before the LLM ever sees the code
- **Smart chunking** — splits large files at function/class boundaries, never mid-statement
- **Confidence scoring** — every comment carries a 0–100% self-rated confidence score
- **"Verify this" label** — comments below 60% confidence are flagged for manual review (epistemic humility)
- **Interactive dashboard** — filter by severity, category, confidence; download Markdown or JSON
- **GitHub PR integration** — optionally post the full review as an inline PR comment

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                       │
│  ┌──────────┐  ┌───────────────┐  ┌──────────┐  ┌──────────┐  │
│  │Dashboard │  │ All Comments  │  │ Verify ⚠ │  │  Export  │  │
│  └──────────┘  └───────────────┘  └──────────┘  └──────────┘  │
└──────────────────────────────┬──────────────────────────────────┘
                               │ results dict
                               ▼
┌─────────────────── ReviewPipeline (agent/pipeline.py) ──────────┐
│                                                                  │
│  Step 1: INGEST                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  agent/ingestion.py                                       │   │
│  │  GitPython.clone_from(url, depth=1) → validate → walk    │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         │ list[{path, size}]                     │
│  Step 2: PARSE (per file)▼                                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  agent/parser.py                                          │   │
│  │  ast.parse() → FunctionInfo, ClassInfo, complexity       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         │ FileAST + formatted context            │
│  Step 3: CHUNK          ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  agent/chunker.py                                         │   │
│  │  Split at AST boundaries → max 3500 chars/chunk          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         │ list[{content, start_line, type}]      │
│  Step 4: REVIEW         ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  agent/reviewer.py                                        │   │
│  │  Groq → strict JSON schema → normalise          │   │
│  │  {severity, category, confidence, title, description,    │   │
│  │   suggestion, line}                                       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         │ list[comment dicts]                    │
│  Step 5: AGGREGATE      ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Severity counts · Category counts · Confidence buckets  │   │
│  │  Per-file quality scores · "Verify this" count           │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
          │ optional
          ▼
┌─────────────────────────────────────┐
│  agent/github_api.py (bonus)        │
│  PyGithub → pr.create_issue_comment │
└─────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone this repository

```bash
git clone https://github.com/your-username/ai-code-review-agent.git
cd ai-code-review-agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in your GROQ_API_KEY
```

Get your Groq API key at [console.groq.com](https://console.groq.com).

### 5. Run the dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📋 Required Tech Stack

| Component     | Technology             | File                  |
| ------------- | ---------------------- | --------------------- |
| Ingestion     | GitPython              | `agent/ingestion.py`  |
| Parsing       | Python `ast`           | `agent/parser.py`     |
| Chunking      | Custom AST-aware       | `agent/chunker.py`    |
| LLM Review    | Groq (Mixtral 8x7B)    | `agent/reviewer.py`   |
| Orchestration | Custom Python pipeline | `agent/pipeline.py`   |
| GitHub API    | PyGithub               | `agent/github_api.py` |
| Dashboard     | Streamlit + Plotly     | `app.py`              |
| Deployment    | Streamlit Cloud        | `streamlit_app.py`    |

---

## 🌐 Deployment (Streamlit Cloud)

1. Push this repo to GitHub (public or shared with evaluator)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → connect your repo → set `app.py` as entry point
4. Add secrets in the Streamlit Cloud dashboard:
   ```
   GROQ_API_KEY = "gsk_..."
   GITHUB_TOKEN = "ghp_..."   # optional
   ```
5. Click **Deploy**

---

## 📁 File Structure

```
ai-code-review-agent/
├── app.py                  # Streamlit dashboard (entry point)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore
├── README.md
│
├── agent/                  # Core pipeline modules
│   ├── __init__.py
│   ├── ingestion.py        # GitHub cloning & file discovery
│   ├── parser.py           # AST parsing (functions, classes, complexity)
│   ├── chunker.py          # Smart file chunking at AST boundaries
│   ├── reviewer.py         # Groq LLM integration + confidence scoring
│   ├── pipeline.py         # Pipeline orchestrator
│   └── github_api.py       # GitHub PR comment posting (bonus)
│
├── utils/
│   ├── __init__.py
│   └── helpers.py          # Report generation, DataFrame conversion, export
│
└── tests/
    ├── __init__.py
    ├── test_ingestion.py
    ├── test_parser.py
    ├── test_chunker.py
    └── test_reviewer.py
```

---

## 🎯 Confidence Scoring System

Every LLM-generated comment includes a **confidence score (0–100%)**:

| Score Range | Label              | Meaning                         |
| ----------- | ------------------ | ------------------------------- |
| 90–100      | Very High          | Definite issue — act on it      |
| 70–89       | High               | Very likely issue               |
| 50–69       | Moderate           | Possible issue                  |
| 30–49       | Low                | Uncertain — code may be correct |
| 0–29        | Very Low           | Speculative                     |
| **< 60**    | **⚠️ verify this** | **Manual review required**      |

The "verify this" label surfaces in the **Verify These** tab and is included in all report exports.

---

## 🐙 GitHub PR Integration (Bonus)

To post the review as an inline PR comment:

1. Enter your GitHub personal access token in the sidebar (needs `repo` scope)
2. Enter the PR number
3. Check **Post review to PR after analysis**
4. Run the review — after completion, click **Post Review to GitHub PR**

---

## ⚠️ Known Limitations

1. **Python only** — The AST parser targets Python files. JavaScript/Go are not yet supported.
2. **File size cap** — Files over 150 KB are skipped to avoid token overflows.
3. **File count cap** — Default max 20 files per run; configurable in the sidebar.
4. **Shallow clone** — Only the latest commit is fetched (`depth=1`). History is unavailable.
5. **Context loss** — Chunked reviews lack cross-chunk context; inter-function bugs may be missed.
6. **LLM hallucinations** — Despite strict prompting, the LLM can still produce false positives. The confidence score mitigates this but does not eliminate it.
7. **Rate limits** — High file counts on fast settings may hit Groq API rate limits. Increase the delay slider if needed.
8. **Private repos** — Currently requires a public repo URL; SSH/token-authenticated cloning is not yet implemented.

---

## 🔭 What I Would Build Next

Given more time, the following would make this production-grade:

1. **JavaScript & Go AST support** — tree-sitter integration for multi-language parsing
2. **Incremental reviews** — only re-review files changed in a PR diff
3. **Vector memory** — store past review results in a vector DB so the agent learns patterns
4. **Custom rule engine** — let teams upload a `.reviewrc.yaml` with project-specific rules
5. **IDE plugin** — VS Code extension that surfaces comments inline as you code
6. **CI/CD integration** — GitHub Actions workflow to trigger reviews on every PR
7. **Batch mode** — CLI entry point for headless pipeline runs in automation

---

## 📜 Data Sources & Third-Party Repos Used for Testing

The following public repositories were used to validate the pipeline during development:

- [psf/requests](https://github.com/psf/requests)
- [pallets/flask](https://github.com/pallets/flask)
- [tiangolo/fastapi](https://github.com/tiangolo/fastapi)

All are open-source and cited here as required by the academic integrity policy.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
