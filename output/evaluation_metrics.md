# Quantitative Ranking Evaluation (IR Metrics, K=5)

Compares 4 pipeline variants against the rubric relevance grades in [`data/eval_labels.json`](../data/eval_labels.json):
- **3** = Strong Fit (core NLP/LLM/RAG match, meets experience/education)
- **2** = Good Fit (solid adjacent/junior AI fit worth interviewing)
- **1** = Partial Fit (adjacent tech or incomplete core skills)
- **0** = Low Fit / Adversarial (unrelated domain or keyword stuffing)

> **Transparency note:** Grades are author-assigned from the target JD rubric for our 14 synthetic profiles (not independent third-party recruiter judgments). Synthetic resumes are used intentionally to avoid committing real candidate PII to a public repository.

| Ranking Variant | NDCG@5 | Precision@5 (rel≥2) | Spearman ρ | Top 5 |
| :--- | :---: | :---: | :---: | :--- |
| **TF-IDF only (lexical baseline)** | `0.817` | `0.80` | `0.665` | Priya Menon, Arjun Nair, Sneha Patel, Siddharth Joshi, Ananya Sharma |
| **BAAI/bge-small-en-v1.5 only (semantic)** | `0.559` | `0.80` | `0.461` | Ananya Sharma, Sneha Patel, Priya Menon, Meera Iyer, Tanya Kapoor |
| **Hybrid (no stuffing penalty)** | `0.807` | `0.80` | `0.647` | Arjun Nair, Priya Menon, Sneha Patel, Ananya Sharma, Meera Iyer |
| **Full Hybrid (with stuffing penalty)** | `0.976` | `1.00` | `0.830` | Arjun Nair, Priya Menon, Ananya Sharma, Meera Iyer, Siddharth Joshi |
