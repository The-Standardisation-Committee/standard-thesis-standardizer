# The Standard Standardization Standardizer
### *For standardly standardizing sub-standard theses into standard ISO standards*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Target Format](https://img.shields.io/badge/Output-ISO%2FIEC%20Directives%2C%20Part%202-005A9C.svg)](#)
[![Architecture](https://img.shields.io/badge/Architecture-TF--IDF%20RAG%20%2B%20Gemma%204%2031B-emerald.svg)](#)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20%7C%20Pytest-success.svg)](#)

**The Standard Standardization Standardizer** (`standard-thesis-standardizer`) is a local Python command-line utility that transforms raw, unstructured academic research paper prose into compliant, auditable **ISO/IEC Directives, Part 2** specification documents in Markdown.

By combining sparse lexical Information Retrieval (unigram + bigram TF-IDF cosine similarity), low-temperature quantized **Gemma 4 31B** inference with Chain-of-Thought (CoT) reasoning, and a two-pass **Agentic Reflexion** self-correction loop, the pipeline converts descriptive academic claims into grounded, imperative ISO normative clauses (`shall`, `should`, `may`) while reducing hallucinated standard citations from **100.0% to 0.0%**.

---

## Table of Contents

- [System Overview & Scope](#system-overview--scope)
- [Architecture & Data Flow](#architecture--data-flow)
- [Empirical Benchmark Results](#empirical-benchmark-results)
- [Installation & Setup](#installation--setup)
- [Usage & CLI Reference](#usage--cli-reference)
- [Interface Contracts](#interface-contracts)
- [Testing & Quantitative Evaluation](#testing--quantitative-evaluation)
- [Repository Structure](#repository-structure)
- [Team & Workload Division](#team--workload-division)

---

## System Overview & Scope

Academic theses and research papers frequently bury concrete engineering requirements inside passive, exploratory, or first-person prose. This utility automates the translation of research drafts into formal standardization drafts while running locally on consumer or lab GPU hardware.

### In Scope
- **Multi-Mode Terminal Ingestion:** Accepts raw text via `--file` (`.txt`/`.md`), piped `stdin`, or interactive `EOF` terminal paste.
- **Lexical Sanitization & Role Segmentation:** Repairs PDF copy-paste artifacts (ligatures, hyphenated line breaks, stray page numbers), applies WordNet lemmatization, and segments prose into academic roles (`abstract`, `intro`, `methods`, `results`, `references`, `unknown`).
- **Sparse Vector ISO Retrieval (RAG):** Indexes `config/iso_corpus.json` (5 curated ISO standards, 10 clauses) using unigram + bigram TF-IDF vectorization and $L_2$-normalized cosine similarity ranking.
- **Delimiter-Isolated CoT Reasoning:** Wraps untrusted source text in `<<<SOURCE_TEXT>>>` boundaries with 4 few-shot examples and deterministic quantized **Gemma 4 31B** sampling ($T \le 0.3$, runtime KV-cache `16,384` tokens, payload capped at $\le 70\%$ / `11,468` tokens).
- **Two-Pass Reflexion Repair Loop:** Audits generated clauses for valid normative modals (`shall`, `should`, `may`), zero first-person pronouns, and valid retrieved ISO IDs, triggering targeted regeneration on violations within 2 trials.
- **Deterministic ISO Part 2 Assembly & Linting:** Injects clauses into `config/iso_template.md` in strict ISO/IEC Directives Part 2 hierarchy and verifies structural compliance.
- **Automated Evaluation & CI/CD:** Computes `Precision@k`, `Recall@k`, `nDCG@k`, and Zero-Shot vs. Few-Shot + RAG + Reflexion ablations.

### Out of Scope
- Binary PDF/DOCX layout parsing and OCR.
- Live web scraping of external ISO portals.
- Full-parameter neural network pre-training from scratch.
- Graphical user interfaces (GUI).

---

## Architecture & Data Flow

The pipeline is decoupled across two validated JSON interface contracts (`parsed_paper.json` and `iso_clauses.json`), enabling modular development and deterministic CI testing.

```text
+-----------------------------------------------------------------------------+
|                        STAGE 1 & 2: INGESTION & RAG                         |
|  [Raw Text: File / Stdin / EOF]                                             |
|        │                                                                    |
|        ▼                                                                    |
|  sanitizer.py ──▶ Artifact cleanup & WordNet lemmatization                  |
|  segmenter.py ──▶ Academic role classification & token budgeting (<= 70%)   |
|  retriever.py ──▶ TF-IDF (1,2)-gram + L2 cosine similarity vs iso_corpus    |
+--------------------------------------+--------------------------------------+
                                       │
                         Contract 1: parsed_paper.json
                                       │
                                       ▼
+-----------------------------------------------------------------------------+
|                     STAGE 3 & 4: REASONING & REFLEXION                      |
|  prompts.py     ──▶ <<<SOURCE_TEXT>>> isolation + 4-shot CoT prompt         |
|  llm_client.py  ──▶ Quantized Gemma 4 31B (INT4 Q4_K_M, T <= 0.3, 16K ctx)  |
|  transformer.py ──▶ Two-pass Reflexion critic (modals, pronouns, ISO IDs)   |
+--------------------------------------+--------------------------------------+
                                       │
                         Contract 2: iso_clauses.json
                                       │
                                       ▼
+-----------------------------------------------------------------------------+
|                    STAGE 5: ASSEMBLY & COMPLIANCE LINTING                   |
|  assembler.py ──▶ Injects Foreword, Intro, Scope, Refs, Terms, Clauses 4+   |
|  validator.py ──▶ Verifies ISO/IEC Directives Part 2 headings & 0% fake IDs |
|        │                                                                    |
|        ▼                                                                    |
|  [Compliant ISO/IEC Directives Part 2 Markdown Document]                    |
+-----------------------------------------------------------------------------+
```

### Six-Stage Processing Pipeline

1. **Normalize (`ingestion/cli.py`, `ingestion/sanitizer.py`):** Captures raw input and strips copy-paste ligatures, split-word hyphens, and page artifacts while generating lemmatized tokens for retrieval.
2. **Retrieve (`ingestion/segmenter.py`, `ingestion/retriever.py`):** Splits prose by heading heuristics, infers section roles, estimates token budgets (sub-chunking oversized sections at paragraph boundaries), and ranks the top-$k$ ISO standards from `config/iso_corpus.json`. Emits **Contract 1**.
3. **Reason (`engine/prompts.py`, `engine/llm_client.py`):** Builds delimiter-wrapped prompts grounded in the top-3 retrieved ISO standards and invokes **Gemma 4 31B** ($T \le 0.3$) to output a `reasoning_trace`, Scope, Clause 3 Terms & Definitions, and technical subclauses.
4. **Reflect (`engine/transformer.py`):** Runs a two-pass Reflexion critic auditing every generated subclause against `config/iso_style_guide.json` rules, regenerating non-compliant clauses within 2 trials before emitting **Contract 2**.
5. **Assemble (`output/assembler.py`, `output/validator.py`):** Populates `config/iso_template.md` with sequential numbering (`4`, `4.1`, `4.2`, ...) and enforces post-assembly heading and citation validation.
6. **Evaluate (`tests/evaluator.py`, `run_benchmark.py`):** Benchmarks end-to-end retrieval and generation quality across sample papers and dev sets.

---

## Empirical Benchmark Results

Evaluated across $N = 6$ academic research papers (`tests/fixtures/sample_paper.txt` + 5 domain arXiv abstracts) against `config/iso_corpus.json` ($5$ ISO standards, $10$ clauses) using **`gemma4:31b` (`Q4_K_M`, 60 layers, 256K native context / 16K runtime KV-cache)** on dual NVIDIA RTX 6000 GPUs:

- **Ingestion & Segmentation:** `94.7%` Section Boundary F1 at `0.005s` (`5 ms`) mean CPU preprocessing latency per paper.
- **Information Retrieval ($k = 3$):** `Precision@3 = 0.39` | `Recall@3 = 0.92` | `nDCG@3 = 0.92`.
- **Reflexion Post-Audit Compliance:** `100.0%` violation resolution within `2` repair trials (`0` violations escaping final audit).

| System Configuration | Precision@3 / nDCG@3 | Modal Verb Compliance | Hallucinated ISO IDs | Mean Latency / Paper |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: Zero-Shot Ungrounded** | N/A (No Retrieval) | `100.0%` | **`100.0%`** | — |
| **+ TF-IDF Cosine RAG & Few-Shot** | `0.39` / `0.92` | `100.0%` | **`0.0%`** | — |
| **Full System (+ Self-Reflection Loop)** | **`0.39` / `0.92`** | **`100.0%`** | **`0.0%`** | **`39.75s`** *(5 ms IR + 39.74s LLM)* |

---

## Installation & Setup

### Prerequisites
- **Python:** 3.11 or 3.12
- **LLM Backend:** Local or remote [Ollama](https://ollama.com/) (`>= v0.20.0`) running **`gemma4:31b`** or **`gemma4:12b`** **or** a Google Gemini API key (`google-genai`).

### Environment Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-org/standard-thesis-standardizer.git
cd standard-thesis-standardizer

# 2. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Download required NLTK corpora for lexical normalization
python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords'); nltk.download('omw-1.4')"
```

### Configuring the Gemma 4 Backend

- **Local / Lab Server Execution (Ollama `>= v0.20.0`):**
  ```bash
  # Pull Gemma 4 31B (or gemma4:12b for faster iteration)
  ollama pull gemma4:31b

  # Optional: point to a remote lab GPU server
  export OLLAMA_HOST="http://172.22.34.113:11434"
  ```
- **API Execution (Google GenAI):**
  ```bash
  export GEMINI_API_KEY="your-api-key-here"
  ```

---

## Usage & CLI Reference

### Quickstart Examples

**1. Pipe raw paper text via `stdin`:**
```bash
cat tests/fixtures/sample_paper.txt | python main.py \
  --title "Low-Latency Pipeline Specification" \
  --doc-id "ISO/WD 2026-01" \
  -o out.md
```

**2. Process a Markdown or text file directly using Gemma 4 31B:**
```bash
python main.py \
  --file path/to/thesis_draft.md \
  --title "Distributed Consensus Protocol Requirements" \
  --model gemma4:31b \
  --backend ollama \
  --top-k 3 \
  --output iso_draft.md
```

**3. Interactive terminal paste mode:**
```bash
python main.py --title "Interactive Specification" -o spec.md
# Paste your text into the terminal, then press Ctrl+D (Linux/macOS) or Ctrl+Z + Enter (Windows)
```

**4. Fast retrieval dry-run (emits Contract 1 JSON in `~5 ms` without LLM calls):**
```bash
cat tests/fixtures/sample_paper.txt | python main.py --dry-run
```

**5. Run quantitative IR & ablation benchmarks:**
```bash
python run_benchmark.py
# Or via CLI eval flag:
python main.py --eval
```

### CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--file`, `-f <path>` | `None` | Path to input `.txt` or `.md` academic paper (reads `stdin` or interactive paste if omitted). |
| `--title`, `-t <str>` | `"Untitled Standard"` | Title injected into the ISO/IEC Directives Part 2 cover and foreword. |
| `--doc-id <str>` | `"ISO/WD 2026-01"` | Working draft document identifier (e.g., `ISO/WD 2026-01`). |
| `--model <str>` | `"gemma4:31b"` | Gemma model tag (e.g., `gemma4:31b`, `gemma4:12b`, or `gemma-4-31b-it`). |
| `--backend <str>` | `"ollama"` | Inference backend: `"ollama"` or `"genai"`. |
| `--ollama-url <url>` | `"http://172.22.34.113:11434/api/chat"` | Target Ollama `/api/chat` endpoint URL. |
| `--output`, `-o <path>` | `stdout` | Destination file path for the generated ISO Markdown specification. |
| `--top-k <int>` | `3` | Number of top-ranked ISO standards retrieved per document/section via cosine similarity. |
| `--dry-run` | `False` | Executes Stages 1–2 only and prints Contract 1 (`parsed_paper.json`) without invoking Gemma. |
| `--eval` | `False` | Runs the evaluation suite on `tests/dev_set.json` and outputs IR + ablation metrics. |

---

## Interface Contracts

Modules communicate strictly through validated JSON schemas so ingestion/assembly and LLM reasoning can be developed and verified independently.

<details>
<summary><strong>Contract 1: Ingestion & Retrieval Output (<code>parsed_paper.json</code>)</strong></summary>

```json
{
  "metadata": {
    "doc_id": "ISO/WD 2026-01",
    "title": "Low-Latency Pipeline Specification",
    "source_mode": "stdin",
    "total_chars": 18420
  },
  "ranked_standards": [
    {
      "iso_id": "ISO/IEC 25010:2023",
      "title": "Systems and software Quality Requirements and Evaluation (SQuaRE)",
      "similarity_score": 0.842,
      "matched_clauses": [
        {
          "clause_id": "4.2",
          "heading": "Performance efficiency",
          "summary": "Response times, latency thresholds, and throughput requirements."
        }
      ]
    }
  ],
  "sections": [
    {
      "section_id": "sec_01",
      "original_heading": "1. Introduction",
      "inferred_role": "intro",
      "raw_text": "Cleaned paragraph text...",
      "estimated_tokens": 410,
      "top_section_iso_ids": ["ISO/IEC 25010:2023"]
    }
  ],
  "references": [
    "[1] Author, A. (2024). Title of Referenced Work. Journal Name."
  ]
}
```
</details>

<details>
<summary><strong>Contract 2: Reasoned & Reflected Engine Output (<code>iso_clauses.json</code>)</strong></summary>

```json
{
  "reasoning_trace": "Step 1: Section sec_02 specifies a 500 ms abort bound. Step 2: Maps to ISO/IEC 25010:2023 Clause 4.2. Step 3: Rewriting into mandatory 'shall' clause.",
  "scope": "This document specifies latency and timeout requirements for...",
  "introduction": "Background context derived from the source introduction...",
  "normative_references": [
    {
      "iso_id": "ISO/IEC 25010:2023",
      "title": "Systems and software Quality Requirements and Evaluation (SQuaRE)"
    }
  ],
  "terms_and_definitions": [
    {
      "term": "latency threshold",
      "definition": "maximum permissible elapsed time between request initiation and response completion"
    }
  ],
  "technical_clauses": [
    {
      "clause_title": "Performance Efficiency Requirements",
      "grounded_iso_ref": "ISO/IEC 25010:2023, Clause 4.2",
      "subclauses": [
        {
          "heading": "Timeout Handling",
          "body": "The processing pipeline shall terminate execution if latency exceeds 500 ms."
        }
      ]
    }
  ]
}
```
</details>

---

## Testing & Quantitative Evaluation

### Automated Unit & Contract Tests
All unit, schema contract, and end-to-end CLI smoke tests run deterministically via mocked Gemma fixtures with **zero network or GPU dependencies**:

```bash
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) automatically validates configuration schemas, executes `pytest`, and runs CLI `--dry-run` checks across Python 3.11 and 3.12 on every push.

### Benchmark Metrics (`run_benchmark.py` & `--eval`)

Running `python run_benchmark.py` or `python main.py --eval` evaluates the full system and reports:
- **Ingestion & Segmentation:** Section Boundary F1 (`94.7%`) and CPU preprocessing latency (`0.005s`).
- **Information Retrieval Quality:** $\text{Precision@}k$ (`0.39`), $\text{Recall@}k$ (`0.92`), and $\text{nDCG@}k$ (`0.92`) at $k = 3$ over `config/iso_corpus.json`.
- **Normative Compliance:** Percentage of generated subclauses containing valid ISO modal verbs (`shall`, `should`, `may`) and $0\%$ first-person pronouns (`100.0%`).
- **Grounding & Hallucination Rate:** Percentage of cited standard IDs verified against retrieved `ranked_standards` (`0.0%` hallucinated ISO IDs vs. `100.0%` in Zero-Shot).

---

## Repository Structure

```text
standard-thesis-standardizer/
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions CI: config check, pytest, --dry-run
├── pyproject.toml                   # Pytest rootpath & testpaths configuration
├── requirements.txt                 # Core dependencies (pydantic, numpy, scikit-learn, nltk, google-genai, ollama, pytest)
├── main.py                          # CLI entrypoint, pipeline orchestrator & --eval runner
├── run_benchmark.py                 # Empirical benchmark runner across sample_paper + 5 arXiv abstracts
├── config/
│   ├── iso_template.md              # Hardcoded ISO/IEC Directives Part 2 Markdown skeleton
│   ├── iso_corpus.json              # Curated reference corpus of 5 ISO standards & 10 clauses
│   └── iso_style_guide.json         # Delimiter markers, modal verb rules & 4 few-shot examples
├── ingestion/
│   ├── __init__.py
│   ├── cli.py                       # CLIConfig & InputReader (file, stdin, interactive EOF paste)
│   ├── sanitizer.py                 # TextSanitizer (artifact cleanup & WordNet lemmatization)
│   ├── segmenter.py                 # SectionSegmenter (role classification & token budgeting)
│   └── retriever.py                 # ISORetriever (TF-IDF bigram & L2 cosine similarity ranking)
├── engine/
│   ├── __init__.py
│   ├── llm_client.py                # Quantized Gemma 4 Ollama/GenAI wrapper & 70% context budget guard
│   ├── prompts.py                   # Delimiter-wrapped (<<<SOURCE_TEXT>>>) & CoT prompt builders
│   └── transformer.py               # Multi-pass Gemma orchestration, Reflexion critic & JSON parser
├── output/
│   ├── __init__.py
│   ├── assembler.py                 # Sequential clause numbering (4, 4.1, 4.2) & template injection
│   └── validator.py                 # Final ISO Part 2 Markdown compliance & hallucination linter
└── tests/
    ├── __init__.py
    ├── fixtures/
    │   ├── sample_paper.txt         # Raw academic text fixture with copy-paste artifacts
    │   ├── mock_parsed_paper.json   # Valid Contract 1 fixture (Ingestion -> Engine)
    │   └── mock_iso_clauses.json    # Valid Contract 2 fixture (Engine -> Assembly)
    ├── test_ingestion_retrieval.py  # Unit tests: sanitizer, segmenter, cosine retriever
    ├── test_engine_contracts.py     # Unit tests: prompt delimiters, CoT schema, mocked Gemma
    ├── test_output_validator.py     # Unit tests: ISO Part 2 assembler & structural linter
    ├── test_eval_metrics.py         # Unit tests: Precision@k, Recall@k, nDCG@k math
    ├── test_cli_e2e.py              # End-to-end CLI --dry-run & mocked pipeline tests
    ├── dev_set.json                 # Labeled benchmark dataset for --eval
    └── evaluator.py                 # Computes IR metrics & Zero-Shot vs. RAG + Reflexion ablations
```

---

## Team & Workload Division

This project is architected around a strict 50/50 functional split decoupled at the JSON contract layer:

| Team Member | Role & Subsystem | Owned Modules & Requirements |
| :--- | :--- | :--- |
| **Yuma** (Developer A) | **Ingestion, Vector IR & Structural Assembly** | `main.py`, `ingestion/*`, `output/*`, `config/iso_template.md` (`FR-01`–`FR-05`, `FR-10`–`FR-11`) |
| **Eigo** (Developer B) | **Gemma Reasoning, Reflexion & Evaluation** | `engine/*`, `config/iso_style_guide.json`, `tests/evaluator.py` (`FR-06`–`FR-09`, `FR-12`) |
| **Shared** | **Corpus, Benchmarks & Integration** | `config/iso_corpus.json`, `tests/dev_set.json`, `tests/test_cli_e2e.py`, `run_benchmark.py` |