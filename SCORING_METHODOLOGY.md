# Scoring Methodology & Model Rationale

This document explains how the Resume Screening Agent scores and ranks candidates, why each model was chosen over alternatives, and what our ablation experiment on the 14 synthetic resumes revealed.

---

## 1. Architecture Overview (Why Hybrid?)

Rather than asking a single LLM to invent numerical scores for every resume, the pipeline separates **reproducible quantitative scoring** from **grounded qualitative explanation**:

```text
Resume (.pdf/.docx/.txt)
   │
   ▼
[1. Parser]          pypdf / python-docx (paragraphs + tables) / UTF-8 text
   │
   ▼
[2. Extractor]       Skill aliases, work-only date merging, education tier,
   │                 adversarial keyword-stuffing detector
   ▼
[3. Hybrid Scorer]   Dense embeddings (BAAI/bge-small-en-v1.5)
   │                 + Lexical TF-IDF (1–2 grams)
   │                 + Structured rubric (skills, experience, education)
   │                 - Stuffing penalty (when flagged)
   ▼
[4. LLM Explainer]   Groq API (openai/gpt-oss-20b) — grounded JSON brief
                     (automatic deterministic fallback if GROQ_API_KEY unset)
```

**Why not pure LLM scoring?**
- Pure LLM scoring is nondeterministic across runs, sensitive to prompt wording and candidate order, harder to calibrate (e.g., justifying `74` vs `81`), and risks hallucinated evidence.
- Keeping scores deterministic makes every rank **auditable, repeatable, and fast**, while the LLM focuses on what it does best: synthesizing readable recruiter rationale, gaps, risk flags, and tailored interview questions from verified evidence.

---

## 2. Final Scoring Formula

Each candidate receives a normalized hybrid score in `[0, 100]`:

$$\text{raw\_score} = 100 \times \bigl( 0.30\,S_{\text{sem}} + 0.15\,S_{\text{tfidf}} + 0.25\,S_{\text{req}} + 0.10\,S_{\text{pref}} + 0.12\,S_{\text{exp}} + 0.08\,S_{\text{edu}} \bigr)$$

$$\text{final\_score} = \operatorname{clip}\bigl(\text{raw\_score} - P_{\text{stuffing}},\; 0,\; 100\bigr)$$

| Component | Weight | Computation | Why Included |
| :--- | :---: | :--- | :--- |
| **Semantic similarity** ($S_{\text{sem}}$) | **30%** | `BAAI/bge-small-en-v1.5` cosine similarity, fixed linear calibration `[0.55, 0.88] → [0, 1]` | Captures meaning, paraphrasing, and domain alignment beyond exact wording. |
| **Lexical similarity** ($S_{\text{tfidf}}$) | **15%** | 1–2 gram TF-IDF cosine similarity (`sublinear_tf=False`), fixed calibration `[0.00, 0.25] → [0, 1]` | Strong precision on rare technical terms (`FastAPI`, `ONNX`, `MLflow`). |
| **Required skills** ($S_{\text{req}}$) | **25%** | Fraction of `jd_config.json` required skills detected (with alias normalization) | Enforces hard role requirements that bi-encoder vectors compress away. |
| **Preferred skills** ($S_{\text{pref}}$) | **10%** | Fraction of preferred skills detected | Rewards bonus tooling (`Docker`, `FastAPI`, `vector database`, `pytest`). |
| **Experience** ($S_{\text{exp}}$) | **12%** | `min(years / min_years, 1.0)` from merged work-only date ranges (Education excluded) | Prevents counting college years as work experience or double-counting overlaps. |
| **Education** ($S_{\text{edu}}$) | **8%** | Ordinal tier (`1.0` ≥ preferred, `0.85` one tier below, `0.70` Bachelor's+, `0.40` Diploma, `0.0` unknown) | Reflects qualification expectations without over-weighting degrees vs skills. |
| **Stuffing penalty** ($P_{\text{stuffing}}$) | **-25 pts** | Applied if **any** adversarial signal triggers (see Section 4) | Protects ranking integrity against repeated keyword spam. |

**Score Tiers**
- `≥ 72`: **Strong Fit**
- `58 – 71.9`: **Good Fit**
- `42 – 57.9`: **Partial Fit**
- `< 42`: **Low Fit**

### Why Fixed-Scale Similarity Calibration?
During testing, we observed raw `BAAI/bge-small-en-v1.5` cosine scores compressed into `[0.651, 0.811]` (a known anisotropy effect of dense bi-encoders), while raw 1–2 gram TF-IDF scores sat in `[0.004, 0.173]`. Combining those raw values directly would drown out TF-IDF and inflate unrelated resumes (e.g., Marketing scored `0.651` raw cosine). Fixed, corpus-independent linear bounds keep scores comparable even if a single resume is added later — and **both raw cosine values are preserved unedited** in `ranked_candidates.json`, `ranked_candidates.csv`, and `ablation_report.md` for full transparency.

---

## 3. Model Selection Rationale

| Layer | Chosen Model / Tool | Why Chosen Over Alternatives |
| :--- | :--- | :--- |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` via `fastembed` (ONNX) | Retrieval-tuned model (~33M params, ~130 MB) outperforming older `all-MiniLM-L6-v2` on semantic retrieval benchmarks. Running via ONNX Runtime avoids shipping a multi-GB PyTorch dependency so reviewers install and run quickly on CPU. |
| **Lexical Baseline** | `scikit-learn` `TfidfVectorizer` (1–2 grams) | Zero-latency, deterministic, interpretable exact-term matching baseline. Kept `sublinear_tf=False` intentionally to expose how raw TF reacts to keyword stuffing during ablation. |
| **LLM Explainer** | Groq API — `openai/gpt-oss-20b` (configurable via `GROQ_MODEL`) | Fast free-tier (`$0`, no credit card) inference with native JSON mode (`response_format={"type": "json_object"}`). Chosen `20B` over `120B` for lower latency and safer free-tier TPM headroom when summarizing structured evidence; users can switch to `openai/gpt-oss-120b` or `qwen/qwen3.8-27b` with one `.env` line. |
| **Safety Net** | Deterministic template fallback | Ensures the agent still runs end-to-end without crashing when a reviewer runs without `GROQ_API_KEY` or encounters a temporary API outage. |

---

## 4. Adversarial Keyword-Stuffing Detector

A candidate is flagged **only** if strong spam signals appear (avoiding false positives on concise legitimate AI resumes):
1. **Adjacent duplicate bursts:** ≥ 3 distinct words repeated back-to-back (e.g., `Python Python Python`).
2. **Extreme skill repetition:** ≥ 4 distinct technical skills each appearing ≥ 6 times.
3. **Extreme skill density:** ≥ 40% of total words are skill keywords (with ≥ 20 total skill hits).

*Iteration note:* Our initial prototype used looser thresholds (25% density, 4× skill repeats), which **falsely flagged 4 genuine AI engineers** (26–28% density because short technical resumes are naturally dense!). Tightening the thresholds eliminated **all 4 false positives** while still catching the adversarial sample (`49%` density, `6–7×` repeats, adjacent duplicates).

---

## 5. Ablation Results (14 Synthetic Resumes)

| Hybrid Rank | Candidate | Hybrid | TF-IDF (Rank) | Semantic (Rank) | Req Skills | Exp (yrs) | Flag |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Arjun Nair (`pdf`) | **84.4** | 0.165 (#2) | 0.764 (#6) | 11/11 | 3.6 | - |
| 2 | Priya Menon (`docx`) | **82.8** | 0.173 (#1) | 0.787 (#3) | 10/11 | 3.0 | - |
| 3 | Ananya Sharma (`txt`) | **78.8** | 0.134 (#5) | 0.811 (#1) | 11/11 | 1.1 | - |
| 4 | Meera Iyer (`pdf`) | **77.1** | 0.115 (#6) | 0.780 (#4) | 11/11 | 2.6 | - |
| 5 | Siddharth Joshi (`pdf`) | **72.1** | 0.137 (#4) | 0.733 (#8) | 10/11 | 3.6 | - |
| 6 | Tanya Kapoor (`txt`) | **66.0** | 0.110 (#7) | 0.767 (#5) | 6/11 | 1.6 | - |
| 7 | Vikram Deshmukh (`docx`) | **58.1** | 0.066 (#9) | 0.720 (#10) | 7/11 | 5.0 | - |
| 8 | Sneha Patel (`txt`) | **57.1** | 0.160 (#3) | 0.795 (#2) | 11/11 | 2.0 | **STUFFING** |
| 9 | Karthik Reddy (`pdf`) | **55.0** | 0.088 (#8) | 0.750 (#7) | 4/11 | 3.6 | - |
| 10 | Dev Bhattacharya (`docx`) | **51.1** | 0.055 (#11) | 0.706 (#11) | 4/11 | 3.5 | - |
| 11 | Rohan Kulkarni (`txt`) | **48.8** | 0.063 (#10) | 0.730 (#9) | 3/11 | 4.5 | - |
| 12 | Kavya Rao (`pdf`) | **36.7** | 0.030 (#12) | 0.652 (#13) | 3/11 | 2.6 | - |
| 13 | Farhan Siddiqui (`txt`) | **33.8** | 0.017 (#13) | 0.669 (#12) | 1/11 | 2.7 | - |
| 14 | Neha Verma (`docx`) | **29.4** | 0.004 (#14) | 0.651 (#14) | 0/11 | 4.0 | - |

### Key Research Takeaways
1. **Even dense Transformer embeddings are vulnerable to keyword stuffing:** Sneha Patel (IT support + repeated keyword block) ranked **#3 on raw TF-IDF (`0.160`)** and **#2 on raw `bge-small` (`0.795`)** — proving semantic embeddings alone cannot replace integrity checks. Our stuffing detector flagged her and dropped her **5 ranks** below all 7 genuine AI/ML candidates.
2. **Paraphrasing exposes keyword-checklist blind spots:** Rohan Kulkarni (quantitative switcher describing *"semantic retrieval"*, *"contextual language representations"*, and *"containerized REST services"*) ranked above CV, BI, Frontend, and Marketing on semantic similarity (`0.730`, `#9`), yet matched only `3/11` exact required-skill aliases (`#11` hybrid). This illustrates a real false-negative risk — and why automated screeners should assist human recruiters rather than auto-reject borderline candidates.
3. **Hybrid scoring balances breadth and depth:** Arjun Nair (`11/11` req, `3.6y`, Master's, production RAG/Docker/CI-CD) edges out Priya Menon (`#1` TF-IDF) and Ananya Sharma (`#1` semantic, `1.1y` internship experience), while clearly elevating all 5 strong AI/NLP profiles above adjacent engineering, domain-mismatch (CV/Robotics), and unrelated roles.

---

## 6. Known Limitations & Fairness Considerations

- **No OCR:** Scanned image-only PDFs return empty text with a warning rather than silently crashing.
- **English-only pipeline:** Both `BAAI/bge-small-en-v1.5` and the regex skill taxonomy target English resumes.
- **Fixed heuristic weights:** Weights (`0.30 / 0.15 / 0.25 / 0.10 / 0.12 / 0.08`) are domain-reasonable defaults, not learned from historical hiring outcomes.
- **Skill extraction false negatives:** Unusual phrasing (e.g., Rohan Kulkarni's profile) can under-count equivalent competence; an LLM-based structured extractor with evidence citations would reduce this gap.
- **Date-range ambiguity:** Non-standard formats like `"2022-24"` (year-only without months) or concurrent part-time work may slightly under/over-estimate tenure.
- **Bias & privacy:** Synthetic resumes are used exclusively. Real candidate PII should not be sent to free-tier cloud LLM APIs; production deployments require explicit consent, zero-retention/self-hosted inference, de-identification of names/institutions, and regular fairness audits.
