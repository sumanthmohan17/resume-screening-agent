# Resume Screening Agent (Hybrid NLP + LLM)

[![Tests](https://github.com/sumanthmohan17/resume-screening-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/sumanthmohan17/resume-screening-agent/actions/workflows/tests.yml)

> **Takes** a job description and a folder of resumes (`.pdf`, `.docx`, `.txt`, `.md`) and **produces** a reproducible, scored, and ranked candidate shortlist with evidence-grounded Groq LLM briefs, interview questions, CSV/JSON exports, and a method ablation report.

Built for the **Rooman AI Challenge — 24-Hour AI Agent Challenge (Junior AI Research Associate)**.

---

## Architecture

```mermaid
flowchart LR
    A["JD + jd_config.json\n+ Resumes (.pdf/.docx/.txt/.md)"] --> B["Parser\n(src/parser.py)"]
    B --> C["Extractor\n(src/extractor.py)\nSkills, Dates, Edu,\nStuffing Detector"]
    C --> D["Hybrid Scorer\n(src/scorer.py)\nBGE-small ONNX + TF-IDF\n+ Rubric − Penalty"]
    D --> E["Groq LLM Explainer\n(src/explainer.py)\nopenai/gpt-oss-20b\n(or offline fallback)"]
    E --> F["CLI & Exports\n(src/cli.py)\nRich Table + CSV / JSON\n+ Ablation Report"]
```

---

## Highlights

- **Multi-format parsing:** Extracts text from `.pdf` (`pypdf`), `.docx` (`python-docx`, including tables), `.txt`, and `.md` with graceful warnings for empty/corrupt files.
- **Deterministic structured extraction:** Normalizes skills via synonym aliases (e.g., `sklearn` → `scikit-learn`, `FAISS` → `vector database`), computes years of experience from merged **work-only** date ranges (excluding Education), and detects education tier.
- **3-signal hybrid NLP scoring:** Combines **dense semantic embeddings** (`BAAI/bge-small-en-v1.5` via ONNX `fastembed`), **lexical similarity** (`TF-IDF` 1–2 grams), and a **structured JD rubric** (required/preferred skills, experience, education).
- **Adversarial keyword-stuffing detection:** Flags repeated keyword bursts, excessive single-skill repetition, and extreme density — applying a `-25 pt` penalty while keeping zero false positives on concise legitimate AI resumes.
- **Real Groq LLM reasoning layer:** Generates structured JSON recruiter briefs (`summary`, `strengths`, `gaps`, `risk_flags`, and 2 tailored `interview_questions`) via Groq (`openai/gpt-oss-20b`, native JSON mode) — with **automatic offline fallback** if `GROQ_API_KEY` is unset.
- **Built-in ablation report:** Compares **TF-IDF vs. Dense Embeddings vs. Hybrid** rankings on the same candidate pool (`output/ablation_report.md`).
- **14 synthetic test resumes:** Includes strong fits, a semantic career-switcher, domain mismatch (CV/Robotics), junior high-potential, unrelated roles, and an adversarial keyword-stuffer.

---

## Project Structure

```text
resume-screening-agent/
├── data/
│   ├── job_description.txt        # Target JD (Junior AI Research Associate)
│   ├── jd_config.json             # Structured required/preferred skills, min yrs, education
│   ├── weights.default.json       # Default customizable scoring weights
│   ├── eval_labels.json           # Author-assigned rubric grades (0–3) for IR metrics
│   └── resumes/                   # 14 synthetic resumes (.pdf, .docx, .txt)
├── output/                        # Committed live Groq sample run outputs
│   ├── ranked_candidates.json     # Full structured results + scores + LLM briefs
│   ├── ranked_candidates.csv      # Spreadsheet-ready shortlist
│   ├── ablation_report.md         # TF-IDF vs Semantic vs Hybrid rank comparison
│   ├── sensitivity_report.md      # ±0.05 weight perturbation stability report
│   └── evaluation_metrics.md      # NDCG@5, Precision@5 & Spearman ρ comparison
├── scripts/
│   ├── generate_sample_resumes.py # Pure-Python generator for the 14 sample resumes
│   ├── sensitivity_check.py       # Checks top-5 shortlist stability across weight shifts
│   └── evaluate_ranking.py        # Computes IR metrics across 4 ranking variants
├── main.py                        # Simple entry point (`python main.py`)
├── src/
│   ├── models.py                  # Pydantic schemas & scoring weights
│   ├── parser.py                  # PDF / DOCX / TXT / MD loader & normalizer
│   ├── extractor.py               # Skills, work dates, education, stuffing detector
│   ├── scorer.py                  # TF-IDF, BGE-small ONNX, calibration, ablation ranks
│   ├── explainer.py               # Groq LLM client (retry + JSON mode) & offline fallback
│   └── cli.py                     # CLI entry point, rich table, CSV/JSON/MD exporters
├── tests/
│   ├── test_parser.py             # Parsing, formats, warnings, JD loading (7 tests)
│   ├── test_extractor.py          # Skills, dates, education, stuffing checks (8 tests)
│   ├── test_scorer.py             # Weights, calibration, tiers, IR metrics (7 tests)
│   └── test_explainer_cli.py      # Groq mock, fallback & end-to-end CLI (6 tests)
├── SCORING_METHODOLOGY.md         # Formula, weights, model rationale & ablation findings
├── requirements.txt               # Pinned dependencies
└── .env.example                   # Optional GROQ_API_KEY & model overrides
```

---

## Quickstart (Reproducible Setup)

**Requirements:** Python 3.10+ (tested on Python 3.10.11).

### 1. Clone and create a virtual environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/sumanthmohan17/resume-screening-agent.git
cd resume-screening-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/sumanthmohan17/resume-screening-agent.git
cd resume-screening-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API key (Optional — free Groq key recommended)

Copy `.env.example` to `.env` and add your free key from [console.groq.com](https://console.groq.com) (no credit card required):

```env
GROQ_API_KEY=your_real_groq_key_here
GROQ_MODEL=openai/gpt-oss-20b
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

> **No API key?** The agent **still runs cleanly out of the box** — parsing all resumes, computing real `BAAI/bge-small-en-v1.5` + TF-IDF hybrid scores, detecting stuffing, and generating deterministic fallback explanations.

### 3. Run the agent end-to-end

**Windows (PowerShell):**
```powershell
python main.py
```

**macOS / Linux:**
```bash
python main.py
```

> *(Equivalently, `python -m src.cli` works too.)* First run note: `fastembed` downloads the compact `BAAI/bge-small-en-v1.5` ONNX model (~130 MB) once and caches it locally.

### Useful CLI options

```bash
# Force deterministic offline explanations (no API calls)
python main.py --no-llm

# Use a stronger Groq model or show more detailed candidate briefs
python main.py --model openai/gpt-oss-120b --top-k 10

# Screen a custom JD and resume folder
python main.py --jd path/to/jd.txt --jd-config path/to/jd_config.json --resumes path/to/resumes --output path/to/out

# Override scoring weights without editing code
python main.py --weights data/weights.default.json

# Run weight sensitivity stability check (±0.05 on all 6 weights)
python scripts/sensitivity_check.py

# Compute NDCG@5, Precision@5 & Spearman ρ across 4 pipeline variants
python scripts/evaluate_ranking.py

# Run fast TF-IDF-only debug mode (skips embedding model)
python main.py --no-embeddings --no-llm
```

### 4. Run unit tests

```bash
pytest -v
```

All 28 tests run completely offline without an API key (split across 4 files in `tests/`), and run automatically on every push via [GitHub Actions CI](.github/workflows/tests.yml).

---

## Sample Output (Live Run with `BAAI/bge-small-en-v1.5` + Groq `openai/gpt-oss-20b`)

```text
                                     Ranked Candidate Shortlist
┌────┬──────────────────┬──────┬───────┬─────────────┬──────┬───────┬───────┬──────┬─────┬──────────┐
│  # │ Candidate        │ Fmt  │ Score │ Tier        │  Sem │ TFIDF │  Req  │  Exp │ ΔTF │ Flag     │
├────┼──────────────────┼──────┼───────┼─────────────┼──────┼───────┼───────┼──────┼─────┼──────────┤
│  1 │ Arjun Nair       │ pdf  │  84.4 │ Strong Fit  │ 0.76 │  0.17 │ 11/11 │ 3.6y │  +1 │ -        │
│  2 │ Priya Menon      │ docx │  82.8 │ Strong Fit  │ 0.79 │  0.17 │ 10/11 │ 3.0y │  -1 │ -        │
│  3 │ Ananya Sharma    │ txt  │  78.8 │ Strong Fit  │ 0.81 │  0.13 │ 11/11 │ 1.1y │  +2 │ -        │
│  4 │ Meera Iyer       │ pdf  │  77.1 │ Strong Fit  │ 0.78 │  0.12 │ 11/11 │ 2.6y │  +2 │ -        │
│  5 │ Siddharth Joshi  │ pdf  │  72.1 │ Strong Fit  │ 0.73 │  0.14 │ 10/11 │ 3.6y │  -1 │ -        │
│  6 │ Tanya Kapoor     │ txt  │  66.0 │ Good Fit    │ 0.77 │  0.11 │ 6/11  │ 1.6y │  +1 │ -        │
│  7 │ Vikram Deshmukh  │ docx │  58.1 │ Good Fit    │ 0.72 │  0.07 │ 7/11  │ 5.0y │  +2 │ -        │
│  8 │ Sneha Patel      │ txt  │  57.1 │ Partial Fit │ 0.80 │  0.16 │ 11/11 │ 2.0y │  -5 │ STUFFING │
│  9 │ Karthik Reddy    │ pdf  │  55.0 │ Partial Fit │ 0.75 │  0.09 │ 4/11  │ 3.6y │  -1 │ -        │
│ 10 │ Dev Bhattacharya │ docx │  51.1 │ Partial Fit │ 0.71 │  0.06 │ 4/11  │ 3.5y │  +1 │ -        │
│ 11 │ Rohan Kulkarni   │ txt  │  48.8 │ Partial Fit │ 0.73 │  0.06 │ 3/11  │ 4.5y │  -1 │ -        │
│ 12 │ Kavya Rao        │ pdf  │  36.7 │ Low Fit     │ 0.65 │  0.03 │ 3/11  │ 2.6y │   0 │ -        │
│ 13 │ Farhan Siddiqui  │ txt  │  33.8 │ Low Fit     │ 0.67 │  0.02 │ 1/11  │ 2.7y │   0 │ -        │
│ 14 │ Neha Verma       │ docx │  29.4 │ Low Fit     │ 0.65 │  0.00 │ 0/11  │ 4.0y │   0 │ -        │
└────┴──────────────────┴──────┴───────┴─────────────┴──────┴───────┴───────┴──────┴─────┴──────────┘
```

Example saved Groq LLM JSON output from [`output/ranked_candidates.json`](output/ranked_candidates.json):

```json
{
  "rank": 1,
  "hybrid_score": 84.38,
  "candidate_name": "Arjun Nair",
  "tier": "Strong Fit",
  "explanation": {
    "mode": "groq_llm",
    "model_used": "openai/gpt-oss-20b",
    "summary": "Arjun Nair has 3.6 years of relevant experience, fully covering all required skills for the Junior AI Research Associate role and exceeding the 1.5-year minimum. His resume demonstrates hands-on work with RAG pipelines, Hugging Face Transformers, FastAPI, Docker, and evaluation benchmarks, which aligns closely with the job's focus on applied LLMs.",
    "strengths": [
      "Built and benchmarked a multi-stage RAG pipeline that improved recall@5 from 0.68 to 0.87, showcasing deep NLP and vector-database expertise.",
      "Productionized inference endpoints using FastAPI, Docker, and CI/CD pipelines, demonstrating strong engineering and deployment skills.",
      "Developed reproducible LLM evaluation harnesses and systematic ablations, evidencing rigorous experimentation and evaluation practices."
    ],
    "gaps": [],
    "risk_flags": [],
    "interview_questions": [
      "Can you walk through the design choices and trade-offs you considered when optimizing the RAG pipeline's recall and latency?",
      "How did you structure the CI/CD pipeline for the FastAPI inference service, and what testing strategies did you employ to ensure reliability?"
    ]
  }
}
```

All 14 candidates in `output/ranked_candidates.json` and `output/ranked_candidates.csv` were generated live via `openai/gpt-oss-20b` (`14/14` `groq_llm`, zero fallbacks). See [`output/ablation_report.md`](output/ablation_report.md) for the method comparison, [`output/evaluation_metrics.md`](output/evaluation_metrics.md) for quantitative IR metrics (`NDCG@5` jumped from **`0.807` → `0.976`**, `Precision@5` **`0.80` → `1.00`**, Spearman ρ **`0.647` → `0.830`** after adding the stuffing penalty), and [`output/sensitivity_report.md`](output/sensitivity_report.md) for weight stability (**12/12** ±0.05 perturbations preserved both the exact Top-5 set and exact Top-5 order).

---

## Design Choices, Tradeoffs & Limitations

Detailed formulas, calibration math, and model comparisons live in [`SCORING_METHODOLOGY.md`](SCORING_METHODOLOGY.md). Key tradeoffs:

- **Deterministic NLP for scoring, LLM for reasoning:** Asking an LLM to directly output scores produces inconsistent, uncalibrated rankings across runs. Separating math (reproducible) from synthesis (readable, grounded) keeps scores auditable while delivering real LLM value.
- **`BAAI/bge-small-en-v1.5` via `fastembed` (ONNX) over PyTorch `sentence-transformers`:** Better retrieval performance than older `all-MiniLM-L6-v2` with a much smaller CPU install, avoiding multi-GB PyTorch downloads.
- **`openai/gpt-oss-20b` over `120b` as default:** Lower latency and safer headroom under Groq's free-tier 8,000 TPM limit for summarizing structured evidence; `120b` and `qwen/qwen3.8-27b` remain one `.env` line away.
- **Keyword stuffing hits *both* TF-IDF and embeddings:** On our adversarial test (`Sneha Patel`), raw TF-IDF ranked her `#3` and raw `bge-small` ranked her `#2` (`0.795`). Our dedicated detector caught the attack and dropped her 5 places below all genuine ML candidates.
- **Rule-based skill extraction blind spot:** Our career-switcher test (`Rohan Kulkarni`) described strong relevant work using paraphrased language (*"semantic retrieval"*, *"contextual language representations"*, *"containerized REST services"*), matching only `3/11` exact aliases despite scoring `#9` semantically. With more time, I would add an **LLM-backed evidence extractor** (requiring verbatim quotes from the resume for each extracted skill).
- **What else I'd improve next:**
  1. Add optional OCR (`tesseract` / vision model) for scanned PDFs.
  2. Add cross-encoder reranking over top-K candidates to capture fine-grained JD↔resume interactions.
  3. De-identify names/colleges before scoring and add subgroup fairness audits.
  4. Learn/validate component weights against real recruiter labels (Spearman rank correlation / NDCG@K) rather than heuristic defaults.
  5. **Privacy:** This repo uses synthetic resumes only; sending real candidate PII to free-tier cloud APIs is unsuitable for production — use self-hosted models or zero-retention enterprise tiers instead.

---

## License / Data Notice

All resumes in `data/resumes/` are **100% synthetic** (`@example.com` emails, `+91-90000-00xxx` placeholder phones, fictional organizations).
