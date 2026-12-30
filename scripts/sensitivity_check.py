"""Weight sensitivity check: tests whether the top-5 shortlist stays stable under ±5% shifts.

Reads pre-computed component scores from `output/ranked_candidates.json` (no API calls
or model reload required), perturbs each weight by ±delta, re-normalizes, and reports
top-5 overlap and any borderline rank flips.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow direct invocation via `python scripts/sensitivity_check.py` as well as `-m`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models import ScoringWeights

DEFAULT_INPUT = Path("output/ranked_candidates.json")
DEFAULT_REPORT = Path("output/sensitivity_report.md")
WEIGHT_FIELDS = [
    "semantic_similarity",
    "tfidf_similarity",
    "required_skills",
    "preferred_skills",
    "experience",
    "education",
]

# Same fixed, corpus-independent calibration constants used by src/scorer.py
BGE_SIM_FLOOR = 0.55
BGE_SIM_CEIL = 0.88
TFIDF_SIM_CEIL = 0.25


def _rescore(results: list[dict[str, Any]], weights: ScoringWeights) -> list[tuple[str, float]]:
    w = weights.normalized()
    scored: list[tuple[str, float]] = []
    for r in results:
        s = r["scores"]
        sem_eff = max(0.0, min(1.0, (s["semantic_similarity"] - BGE_SIM_FLOOR) / (BGE_SIM_CEIL - BGE_SIM_FLOOR)))
        tfidf_eff = max(0.0, min(1.0, s["tfidf_similarity"] / TFIDF_SIM_CEIL))
        raw = (
            w.semantic_similarity * sem_eff
            + w.tfidf_similarity * tfidf_eff
            + w.required_skills * s["required_skill_ratio"]
            + w.preferred_skills * s["preferred_skill_ratio"]
            + w.experience * s["experience_score"]
            + w.education * s["education_score"]
        ) * 100.0
        final = round(max(0.0, min(100.0, raw - s["stuffing_penalty"])), 2)
        scored.append((r["candidate_name"], final))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def run_sensitivity_check(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_REPORT,
    delta: float = 0.05,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = payload["results"]
    base_weights = ScoringWeights(**payload["weights"]).normalized()

    base_ranked = _rescore(results, base_weights)
    base_top = [name for name, _ in base_ranked[:top_k]]
    base_top_set = set(base_top)

    rows: list[dict[str, Any]] = []
    for field in WEIGHT_FIELDS:
        base_val = getattr(base_weights, field)
        for sign in (-1, 1):
            new_val = max(0.01, round(base_val + sign * delta, 4))
            perturbed_dict = base_weights.model_dump()
            perturbed_dict[field] = new_val
            perturbed = ScoringWeights(**perturbed_dict).normalized()
            ranked = _rescore(results, perturbed)
            top_names = [name for name, _ in ranked[:top_k]]
            overlap = len(base_top_set & set(top_names))
            exact_order = top_names == base_top
            entered = [n for n in top_names if n not in base_top_set]
            exited = [n for n in base_top if n not in set(top_names)]
            rows.append(
                {
                    "field": field,
                    "direction": f"{'+' if sign > 0 else '-'}{delta:.2f}",
                    "new_norm_weight": round(getattr(perturbed, field), 3),
                    "overlap": overlap,
                    "exact_order": exact_order,
                    "entered": entered,
                    "exited": exited,
                    "top_names": top_names,
                }
            )

    full_overlap_count = sum(1 for r in rows if r["overlap"] == top_k)
    exact_order_count = sum(1 for r in rows if r["exact_order"])

    lines = [
        f"# Weight Sensitivity Report (±{delta:.2f} Perturbations)",
        "",
        f"Baseline Top {top_k}: **" + " → ".join(base_top) + "**",
        "",
        f"- Scenarios tested: **{len(rows)}** (±{delta:.2f} on each of the 6 weights, re-normalized)",
        f"- Top-{top_k} membership unchanged ({top_k}/{top_k} overlap): **{full_overlap_count}/{len(rows)}**",
        f"- Exact Top-{top_k} ordering unchanged: **{exact_order_count}/{len(rows)}**",
        "",
        f"| Perturbed Weight | Shift | Effective Weight | Top-{top_k} Overlap | Exact Order? | Swaps |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        swap_text = "-"
        if r["entered"] or r["exited"]:
            swap_text = f"In: {', '.join(r['entered'])} / Out: {', '.join(r['exited'])}"
        elif not r["exact_order"]:
            swap_text = "Order shifted within Top-" + str(top_k)
        lines.append(
            f"| `{r['field']}` | `{r['direction']}` | {r['new_norm_weight']:.3f} | "
            f"{r['overlap']}/{top_k} | {'Yes' if r['exact_order'] else 'No'} | {swap_text} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run weight sensitivity check on ranked outputs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    rows = run_sensitivity_check(args.input, args.output, args.delta, args.top_k)
    stable = sum(1 for r in rows if r["overlap"] == args.top_k)
    print(f"Sensitivity check complete: {stable}/{len(rows)} perturbations kept identical Top-{args.top_k} set.")
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()
