"""Unit tests for Groq LLM explainer (mocked), offline fallback, and CLI outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from src.cli import run_pipeline
from src.explainer import CandidateExplainer, _is_usable_api_key, _strip_code_fences
from src.extractor import parse_resume_to_model
from src.models import JDRequirements
from src.scorer import classify_tier, score_candidates

ROOT = Path(__file__).resolve().parent.parent


def _sample_case() -> tuple[JDRequirements, object, object]:
    jd = JDRequirements(
        title="AI Associate",
        raw_text="Python PyTorch NLP RAG Docker",
        required_skills=["python", "pytorch"],
        preferred_skills=["docker"],
        min_years_experience=1.0,
    )
    resume = parse_resume_to_model(
        "CAND-1",
        Path("sample.txt"),
        "Alice Kumar\nPython and PyTorch developer\n2 years of experience\nB.Tech CS",
        [],
    )
    scores, _, _, _ = score_candidates(jd, [resume], disable_embeddings=True)
    return jd, resume, scores[0]


def test_api_key_placeholder_detection() -> None:
    assert _is_usable_api_key(None) is False
    assert _is_usable_api_key("") is False
    assert _is_usable_api_key("your_groq_api_key_here") is False
    assert _is_usable_api_key("example_non_placeholder_key") is True


def test_strip_code_fences_extracts_json() -> None:
    fenced = "Here is the result:\n```json\n{\"summary\": \"ok\"}\n```\nThanks!"
    assert json.loads(_strip_code_fences(fenced)) == {"summary": "ok"}


def test_offline_explainer_fallback_without_key() -> None:
    jd, resume, scores = _sample_case()
    explainer = CandidateExplainer(api_key="", use_llm=True)
    assert explainer.llm_enabled is False
    exp = explainer.explain(jd, resume, scores, classify_tier(scores.total_score))
    assert exp.mode == "offline_fallback"
    assert len(exp.interview_questions) >= 1


def test_mocked_groq_llm_success() -> None:
    jd, resume, scores = _sample_case()
    mock_json = json.dumps(
        {
            "summary": "Strong Python and PyTorch match.",
            "strengths": ["2 yrs experience", "Core Python/PyTorch skills"],
            "gaps": ["Docker not mentioned"],
            "risk_flags": [],
            "interview_questions": ["Describe a PyTorch model you shipped."],
        }
    )

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=mock_json))]
            )

    explainer = CandidateExplainer(api_key="", use_llm=False)
    explainer.llm_enabled = True
    explainer.min_interval_seconds = 0.0
    explainer.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    exp = explainer.explain(jd, resume, scores, classify_tier(scores.total_score))
    assert exp.mode == "groq_llm"
    assert exp.summary == "Strong Python and PyTorch match."
    assert exp.gaps == ["Docker not mentioned"]


def test_mocked_groq_failure_falls_back_cleanly() -> None:
    jd, resume, scores = _sample_case()

    class BrokenCompletions:
        def create(self, **kwargs):
            raise RuntimeError("simulated 429 rate limit")

    explainer = CandidateExplainer(api_key="", use_llm=False, min_interval_seconds=0.0, max_retries=1)
    explainer.llm_enabled = True
    explainer.client = SimpleNamespace(chat=SimpleNamespace(completions=BrokenCompletions()))

    exp = explainer.explain(jd, resume, scores, classify_tier(scores.total_score))
    assert exp.mode == "offline_fallback"
    assert any("LLM unavailable" in f for f in exp.risk_flags)


def test_end_to_end_pipeline_writes_all_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    results = run_pipeline(
        jd_path=ROOT / "data" / "job_description.txt",
        jd_config_path=ROOT / "data" / "jd_config.json",
        resumes_dir=ROOT / "data" / "resumes",
        output_dir=out_dir,
        use_llm=False,
        disable_embeddings=True,
        top_k_details=2,
    )
    assert len(results) == 14
    assert results[0].rank == 1
    assert results[0].hybrid_score >= results[-1].hybrid_score

    json_file = out_dir / "ranked_candidates.json"
    csv_file = out_dir / "ranked_candidates.csv"
    ablation_file = out_dir / "ablation_report.md"
    assert json_file.exists() and csv_file.exists() and ablation_file.exists()

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["total_candidates"] == 14

    with csv_file.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14
