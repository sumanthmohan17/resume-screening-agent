"""Command-line entry point for the Hybrid NLP + LLM Resume Screening Agent."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.explainer import CandidateExplainer, DEFAULT_GROQ_MODEL
from src.extractor import parse_resume_to_model
from src.models import CandidateResult, ScoringWeights
from src.parser import extract_document_text, load_job_description, load_resume_files, load_weights
from src.scorer import classify_tier, score_candidates

console = Console(width=105)


def _tier_style(tier: str) -> str:
    return {
        "Strong Fit": "bold green",
        "Good Fit": "cyan",
        "Partial Fit": "yellow",
        "Low Fit": "red",
    }.get(tier, "white")


def write_csv(results: list[CandidateResult], path: Path) -> None:
    fieldnames = [
        "rank",
        "candidate_name",
        "file_name",
        "file_type",
        "hybrid_score",
        "tier",
        "semantic_similarity",
        "semantic_rank",
        "tfidf_similarity",
        "tfidf_rank",
        "required_skill_ratio",
        "preferred_skill_ratio",
        "experience_score",
        "education_score",
        "stuffing_penalty",
        "years_experience",
        "education_label",
        "keyword_stuffing_flag",
        "matched_required_skills",
        "missing_required_skills",
        "matched_preferred_skills",
        "explanation_mode",
        "explanation_model",
        "summary",
        "strengths",
        "gaps",
        "risk_flags",
        "interview_questions",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "rank": r.rank,
                    "candidate_name": r.candidate_name,
                    "file_name": r.file_name,
                    "file_type": r.file_type,
                    "hybrid_score": r.hybrid_score,
                    "tier": r.tier,
                    "semantic_similarity": r.scores.semantic_similarity,
                    "semantic_rank": r.semantic_rank,
                    "tfidf_similarity": r.scores.tfidf_similarity,
                    "tfidf_rank": r.tfidf_rank,
                    "required_skill_ratio": r.scores.required_skill_ratio,
                    "preferred_skill_ratio": r.scores.preferred_skill_ratio,
                    "experience_score": r.scores.experience_score,
                    "education_score": r.scores.education_score,
                    "stuffing_penalty": r.scores.stuffing_penalty,
                    "years_experience": r.years_experience,
                    "education_label": r.education_label,
                    "keyword_stuffing_flag": r.keyword_stuffing_flag,
                    "matched_required_skills": ", ".join(r.scores.matched_required_skills),
                    "missing_required_skills": ", ".join(r.scores.missing_required_skills),
                    "matched_preferred_skills": ", ".join(r.scores.matched_preferred_skills),
                    "explanation_mode": r.explanation.mode,
                    "explanation_model": r.explanation.model_used,
                    "summary": r.explanation.summary,
                    "strengths": " | ".join(r.explanation.strengths),
                    "gaps": " | ".join(r.explanation.gaps),
                    "risk_flags": " | ".join(r.explanation.risk_flags),
                    "interview_questions": " | ".join(r.explanation.interview_questions),
                }
            )


def write_ablation_markdown(
    results: list[CandidateResult],
    jd_title: str,
    embed_label: str,
    path: Path,
) -> None:
    lines = [
        f"# Ranking Ablation Report — {jd_title}",
        "",
        f"Compares lexical baseline (**TF-IDF**), dense semantic similarity (**{embed_label}**), "
        "and the final **Hybrid Score** (with structured rubric & stuffing penalty).",
        "",
        "| Hybrid Rank | Candidate | Hybrid | TF-IDF Sim (Rank) | Semantic Sim (Rank) | Req Skills | Exp (yrs) | Flag |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        total_req = len(r.scores.matched_required_skills) + len(r.scores.missing_required_skills)
        flag = "STUFFING" if r.keyword_stuffing_flag else "-"
        lines.append(
            f"| {r.rank} | {r.candidate_name} (`{r.file_type}`) | **{r.hybrid_score:.1f}** | "
            f"{r.scores.tfidf_similarity:.3f} (#{r.tfidf_rank}) | "
            f"{r.scores.semantic_similarity:.3f} (#{r.semantic_rank}) | "
            f"{len(r.scores.matched_required_skills)}/{total_req} | "
            f"{r.years_experience:.1f} | {flag} |"
        )
    lines.extend(["", "## Key Rank Shifts (Δ ≥ 2)"])
    shifts = [
        r for r in results if abs(r.tfidf_rank - r.rank) >= 2 or abs(r.tfidf_rank - r.semantic_rank) >= 2
    ]
    if not shifts:
        lines.append("- No major rank shifts (≥ 2 positions) observed on this dataset.")
    else:
        for r in shifts:
            lines.append(
                f"- **{r.candidate_name}**: Hybrid #{r.rank}, TF-IDF #{r.tfidf_rank}, "
                f"Semantic #{r.semantic_rank}"
                + (f" — *{r.keyword_stuffing_detail}*" if r.keyword_stuffing_flag else "")
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(
    results: list[CandidateResult],
    jd_title: str,
    embed_label: str,
    explanation_mode_note: str,
    top_k_details: int = 5,
) -> None:
    console.print(
        Panel.fit(
            f"[bold]Resume Screening Agent[/bold]\n"
            f"Role: [cyan]{jd_title}[/cyan]  |  Candidates: [bold]{len(results)}[/bold]\n"
            f"Embeddings: [green]{embed_label}[/green]  |  Explainer: {explanation_mode_note}",
            border_style="blue",
        )
    )

    table = Table(title="Ranked Candidate Shortlist", show_lines=False, header_style="bold magenta")
    table.add_column("#", justify="right", width=2)
    table.add_column("Candidate", min_width=16, max_width=20)
    table.add_column("Fmt", justify="center", width=4)
    table.add_column("Score", justify="right", width=5)
    table.add_column("Tier", width=11)
    table.add_column("Sem", justify="right", width=4)
    table.add_column("TFIDF", justify="right", width=5)
    table.add_column("Req", justify="center", width=5)
    table.add_column("Exp", justify="right", width=4)
    table.add_column("ΔTF", justify="right", width=3)
    table.add_column("Flag", width=8)

    for r in results:
        total_req = len(r.scores.matched_required_skills) + len(r.scores.missing_required_skills)
        delta = r.tfidf_rank - r.rank
        delta_str = f"+{delta}" if delta > 0 else str(delta)
        flag_str = "[bold red]STUFFING[/bold red]" if r.keyword_stuffing_flag else "-"
        table.add_row(
            str(r.rank),
            r.candidate_name,
            r.file_type,
            f"{r.hybrid_score:.1f}",
            f"[{_tier_style(r.tier)}]{r.tier}[/{_tier_style(r.tier)}]",
            f"{r.scores.semantic_similarity:.2f}",
            f"{r.scores.tfidf_similarity:.2f}",
            f"{len(r.scores.matched_required_skills)}/{total_req}",
            f"{r.years_experience:.1f}y",
            delta_str,
            flag_str,
        )
    console.print(table)

    console.print(f"\n[bold]Top {min(top_k_details, len(results))} Candidate Briefs:[/bold]")
    for r in results[:top_k_details]:
        strengths = "\n".join(f"  + {s}" for s in r.explanation.strengths)
        gaps = "\n".join(f"  - {g}" for g in r.explanation.gaps)
        qs = "\n".join(f"  ? {q}" for q in r.explanation.interview_questions)
        flags = (
            "\n[bold red]Flags:[/bold red]\n" + "\n".join(f"  ! {f}" for f in r.explanation.risk_flags)
            if r.explanation.risk_flags
            else ""
        )
        console.print(
            Panel(
                f"{r.explanation.summary}\n\n"
                f"[green]Strengths:[/green]\n{strengths}\n"
                f"[yellow]Gaps:[/yellow]\n{gaps}{flags}\n"
                f"[cyan]Suggested Interview Questions:[/cyan]\n{qs}",
                title=f"#{r.rank} {r.candidate_name} — {r.hybrid_score:.1f}/100 ({r.tier}) [{r.explanation.mode}]",
                border_style="green" if r.tier == "Strong Fit" else "cyan" if r.tier == "Good Fit" else "yellow",
            )
        )


def run_pipeline(
    jd_path: Path,
    jd_config_path: Path | None,
    resumes_dir: Path,
    output_dir: Path,
    use_llm: bool = True,
    groq_model: str | None = None,
    embedding_model: str | None = None,
    disable_embeddings: bool = False,
    top_k_details: int = 5,
    weights_path: Path | None = None,
) -> list[CandidateResult]:
    jd = load_job_description(jd_path, jd_config_path)
    files = load_resume_files(resumes_dir)
    extra_skills = list(set(jd.required_skills + jd.preferred_skills))

    parsed_resumes = []
    for idx, fpath in enumerate(files, start=1):
        text, warnings = extract_document_text(fpath)
        parsed = parse_resume_to_model(
            candidate_id=f"CAND-{idx:02d}",
            file_path=fpath,
            raw_text=text,
            parse_warnings=warnings,
            extra_skills=extra_skills,
        )
        parsed_resumes.append(parsed)

    resolved_embed_model = embedding_model or os.getenv("EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5"
    weights = load_weights(weights_path)
    breakdowns, tfidf_ranks, semantic_ranks, embed_label = score_candidates(
        jd=jd,
        resumes=parsed_resumes,
        weights=weights,
        embedding_model=resolved_embed_model,
        disable_embeddings=disable_embeddings,
    )

    explainer = CandidateExplainer(model=groq_model, use_llm=use_llm)
    if explainer.fallback_reason:
        console.print(f"[yellow]Note:[/yellow] {explainer.fallback_reason}")

    # Pair, sort by hybrid score descending (tie-break by semantic then required skills)
    paired = list(zip(parsed_resumes, breakdowns, tfidf_ranks, semantic_ranks))
    paired.sort(
        key=lambda item: (
            item[1].total_score,
            item[1].semantic_similarity,
            item[1].required_skill_ratio,
        ),
        reverse=True,
    )

    results: list[CandidateResult] = []
    for rank, (resume, scores, tfidf_rk, sem_rk) in enumerate(paired, start=1):
        tier = classify_tier(scores.total_score)
        explanation = explainer.explain(jd, resume, scores, tier)
        results.append(
            CandidateResult(
                rank=rank,
                hybrid_score=scores.total_score,
                tfidf_rank=tfidf_rk,
                semantic_rank=sem_rk,
                candidate_id=resume.candidate_id,
                candidate_name=resume.candidate_name,
                file_name=resume.file_name,
                file_type=resume.file_type,
                word_count=resume.word_count,
                years_experience=resume.years_experience,
                experience_evidence=resume.experience_evidence,
                education_label=resume.education_label,
                keyword_stuffing_flag=resume.keyword_stuffing_flag,
                keyword_stuffing_detail=resume.keyword_stuffing_detail,
                tier=tier,  # type: ignore[arg-type]
                scores=scores,
                explanation=explanation,
                parse_warnings=resume.parse_warnings,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ranked_candidates.json"
    csv_path = output_dir / "ranked_candidates.csv"
    ablation_path = output_dir / "ablation_report.md"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_title": jd.title,
        "jd_file": str(jd_path),
        "resumes_dir": str(resumes_dir),
        "total_candidates": len(results),
        "models": {
            "embedding_model": embed_label,
            "lexical_method": "TF-IDF (1-2 grams, cosine similarity)",
            "llm_model": explainer.model if explainer.llm_enabled else "offline_fallback",
            "llm_enabled": explainer.llm_enabled,
        },
        "weights": weights.normalized().model_dump(),
        "results": [r.model_dump() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(results, csv_path)
    write_ablation_markdown(results, jd.title, embed_label, ablation_path)

    mode_note = (
        f"[green]Groq LLM ({explainer.model})[/green]"
        if explainer.llm_enabled
        else "[yellow]Offline fallback[/yellow]"
    )
    print_summary(results, jd.title, embed_label, mode_note, top_k_details=top_k_details)
    console.print(
        f"\n[bold green]Saved outputs:[/bold green] {json_path}, {csv_path}, {ablation_path}"
    )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hybrid NLP + Groq LLM Resume Screening Agent"
    )
    parser.add_argument("--jd", type=Path, default=Path("data/job_description.txt"))
    parser.add_argument("--jd-config", type=Path, default=Path("data/jd_config.json"))
    parser.add_argument("--resumes", type=Path, default=Path("data/resumes"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--weights", type=Path, default=None, help="Optional JSON file overriding scoring weights.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of detailed briefs to print.")
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic offline explanations.")
    parser.add_argument("--no-embeddings", action="store_true", help="Use TF-IDF only (faster debug run).")
    parser.add_argument("--model", type=str, default=None, help=f"Override Groq model (default: {DEFAULT_GROQ_MODEL}).")
    parser.add_argument("--embed-model", type=str, default=None, help="Override fastembed ONNX model.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure Unicode box-drawing and arrows render cleanly on Windows cp1252 terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    load_dotenv()
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        jd_cfg = args.jd_config if args.jd_config and args.jd_config.exists() else None
        run_pipeline(
            jd_path=args.jd,
            jd_config_path=jd_cfg,
            resumes_dir=args.resumes,
            output_dir=args.output,
            use_llm=not args.no_llm,
            groq_model=args.model,
            embedding_model=args.embed_model,
            disable_embeddings=args.no_embeddings,
            top_k_details=args.top_k,
            weights_path=args.weights,
        )
        return 0
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
