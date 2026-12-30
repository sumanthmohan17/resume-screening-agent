"""Quantitative IR evaluation comparing 4 ranking variants against ground-truth labels.

Computes:
- NDCG@5 (Normalized Discounted Cumulative Gain — rewards putting grade-3 matches first)
- Precision@5 (fraction of top 5 with relevance grade >= 2)
- Spearman rank correlation (overall agreement across all 14 candidates)

Note on transparency: relevance grades in `data/eval_labels.json` are author-assigned
from the target JD rubric for the 14 synthetic profiles (not external recruiter labels).
Reads pre-computed signals from `output/ranked_candidates.json` (no API calls needed).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Allow direct invocation via `python scripts/evaluate_ranking.py` as well as `-m`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models import ScoringWeights

DEFAULT_INPUT = Path("output/ranked_candidates.json")
DEFAULT_LABELS = Path("data/eval_labels.json")
DEFAULT_REPORT = Path("output/evaluation_metrics.md")

BGE_SIM_FLOOR = 0.55
BGE_SIM_CEIL = 0.88
TFIDF_SIM_CEIL = 0.25


def dcg_at_k(relevances: list[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += (2**rel - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(relevances: list[int], ideal_relevances: list[int], k: int = 5) -> float:
    idcg = dcg_at_k(sorted(ideal_relevances, reverse=True), k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(relevances, k) / idcg


def precision_at_k(relevances: list[int], k: int = 5, threshold: int = 2) -> float:
    top = relevances[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r >= threshold) / len(top)


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i], reverse=True)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(scores: list[float], labels: list[int]) -> float:
    if len(scores) < 2:
        return 0.0
    rx = _average_ranks(scores)
    ry = _average_ranks([float(x) for x in labels])
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _hybrid_no_penalty(r: dict[str, Any], w: ScoringWeights) -> float:
    s = r["scores"]
    sem_eff = max(0.0, min(1.0, (s["semantic_similarity"] - BGE_SIM_FLOOR) / (BGE_SIM_CEIL - BGE_SIM_FLOOR)))
    tfidf_eff = max(0.0, min(1.0, s["tfidf_similarity"] / TFIDF_SIM_CEIL))
    return (
        w.semantic_similarity * sem_eff
        + w.tfidf_similarity * tfidf_eff
        + w.required_skills * s["required_skill_ratio"]
        + w.preferred_skills * s["preferred_skill_ratio"]
        + w.experience * s["experience_score"]
        + w.education * s["education_score"]
    ) * 100.0


def evaluate_variants(
    input_path: Path = DEFAULT_INPUT,
    labels_path: Path = DEFAULT_LABELS,
    output_path: Path = DEFAULT_REPORT,
    k: int = 5,
) -> list[dict[str, Any]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    label_map: dict[str, int] = {
        entry["file_name"]: int(entry["relevance"]) for entry in labels_data["labels"]
    }

    results: list[dict[str, Any]] = payload["results"]
    weights = ScoringWeights(**payload["weights"]).normalized()

    items = [r for r in results if r["file_name"] in label_map]
    all_labels = [label_map[r["file_name"]] for r in items]

    variants = [
        ("TF-IDF only (lexical baseline)", lambda r: float(r["scores"]["tfidf_similarity"])),
        ("BAAI/bge-small-en-v1.5 only (semantic)", lambda r: float(r["scores"]["semantic_similarity"])),
        ("Hybrid (no stuffing penalty)", lambda r: _hybrid_no_penalty(r, weights)),
        ("Full Hybrid (with stuffing penalty)", lambda r: float(r["hybrid_score"])),
    ]

    metrics: list[dict[str, Any]] = []
    for name, scorer_fn in variants:
        scores = [scorer_fn(r) for r in items]
        order = sorted(range(len(items)), key=lambda i: scores[i], reverse=True)
        ordered_rels = [label_map[items[i]["file_name"]] for i in order]
        top_names = [items[i]["candidate_name"] for i in order[:k]]
        metrics.append(
            {
                "variant": name,
                "ndcg_k": round(ndcg_at_k(ordered_rels, all_labels, k=k), 4),
                "precision_k": round(precision_at_k(ordered_rels, k=k, threshold=2), 4),
                "spearman": round(spearman_correlation(scores, all_labels), 4),
                "top_k": top_names,
            }
        )

    lines = [
        f"# Quantitative Ranking Evaluation (IR Metrics, K={k})",
        "",
        "Compares 4 pipeline variants against the rubric relevance grades in [`data/eval_labels.json`](../data/eval_labels.json):",
        "- **3** = Strong Fit (core NLP/LLM/RAG match, meets experience/education)",
        "- **2** = Good Fit (solid adjacent/junior AI fit worth interviewing)",
        "- **1** = Partial Fit (adjacent tech or incomplete core skills)",
        "- **0** = Low Fit / Adversarial (unrelated domain or keyword stuffing)",
        "",
        "> **Transparency note:** Grades are author-assigned from the target JD rubric for our 14 synthetic profiles (not independent third-party recruiter judgments). Synthetic resumes are used intentionally to avoid committing real candidate PII to a public repository.",
        "",
        f"| Ranking Variant | NDCG@{k} | Precision@{k} (rel≥2) | Spearman ρ | Top {k} |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for m in metrics:
        lines.append(
            f"| **{m['variant']}** | `{m['ndcg_k']:.3f}` | `{m['precision_k']:.2f}` | `{m['spearman']:.3f}` | "
            + ", ".join(m["top_k"])
            + " |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute NDCG@5, Precision@5, and Spearman rho.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    rows = evaluate_variants(args.input, args.labels, args.output, args.k)
    for row in rows:
        print(
            f"{row['variant']:<40} NDCG@{args.k}={row['ndcg_k']:.3f}  "
            f"P@{args.k}={row['precision_k']:.2f}  Spearman={row['spearman']:.3f}"
        )
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()
