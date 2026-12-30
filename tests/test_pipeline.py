"""Unit tests for parsing, structured extraction, scoring, and offline fallback."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from docx import Document

from src.explainer import CandidateExplainer
from src.extractor import (
    detect_keyword_stuffing,
    extract_education,
    extract_experience,
    extract_skills,
    parse_resume_to_model,
)
from src.models import EducationLevel, JDRequirements, ScoringWeights
from src.parser import extract_document_text, load_job_description
from src.scorer import classify_tier, compute_tfidf_scores, score_candidates

ROOT = Path(__file__).resolve().parent.parent


def test_parse_all_sample_formats() -> None:
    resumes_dir = ROOT / "data" / "resumes"
    for sample in (
        "01_arjun_nair_strong_ml.pdf",
        "02_priya_menon_strong_research.docx",
        "03_rohan_kulkarni_semantic_switcher.txt",
    ):
        text, warnings = extract_document_text(resumes_dir / sample)
        assert len(text.split()) > 80, f"Unexpectedly short parse for {sample}"
        assert not any("Failed to parse" in w for w in warnings)


def test_parse_docx_table(tmp_path: Path) -> None:
    docx_path = tmp_path / "table_resume.docx"
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Jane Doe"
    table.cell(0, 1).text = "Python, PyTorch, FastAPI"
    doc.save(str(docx_path))

    text, warnings = extract_document_text(docx_path)
    assert "Jane Doe" in text
    assert "PyTorch" in text
    assert warnings == []


def test_unsupported_format_raises(tmp_path: Path) -> None:
    bad = tmp_path / "resume.xyz"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_document_text(bad)


def test_skill_alias_normalization_and_word_boundaries() -> None:
    sample = "Worked in digital marketing with sklearn, FAISS, PostgreSQL, and CI/CD."
    skills, _ = extract_skills(sample)
    assert "scikit-learn" in skills
    assert "vector database" in skills
    assert "sql" in skills
    assert "ci/cd" in skills
    assert "git" not in skills  # "digital" must NOT falsely trigger "git"

    gh_skills, _ = extract_skills("Deployed via GitHub Actions.")
    assert "ci/cd" in gh_skills
    assert "git" in gh_skills


def test_experience_excludes_education_and_merges_overlaps() -> None:
    resume = """
    EXPERIENCE
    Engineer A (Jan 2024 - Dec 2025)
    Engineer B (Jun 2024 - Dec 2025)

    EDUCATION
    B.Tech Computer Science (2018 - 2022)
    """
    years, evidence = extract_experience(resume, reference_date=date(2026, 12, 30))
    assert years == pytest.approx(2.0, abs=0.1)
    assert "Date ranges" in evidence


def test_education_detection() -> None:
    assert extract_education("Ph.D. in Computer Science")[0] == EducationLevel.PHD
    assert extract_education("M.Tech in AI")[0] == EducationLevel.MASTERS
    assert extract_education("B.Tech in CSE")[0] == EducationLevel.BACHELORS
    assert extract_education("Diploma in Web Design")[0] == EducationLevel.DIPLOMA
    assert extract_education("High school certificate")[0] == EducationLevel.UNKNOWN


def test_keyword_stuffing_flag_on_adversarial_sample() -> None:
    stuffer_path = ROOT / "data" / "resumes" / "08_sneha_patel_keyword_stuffer.txt"
    text, _ = extract_document_text(stuffer_path)
    _, counts = extract_skills(text)
    flagged, detail = detect_keyword_stuffing(text, counts, len(text.split()))
    assert flagged is True
    assert "Keyword stuffing" in detail

    for legitimate_name in (
        "01_arjun_nair_strong_ml.pdf",
        "02_priya_menon_strong_research.docx",
        "03_rohan_kulkarni_semantic_switcher.txt",
        "06_ananya_sharma_junior_potential.txt",
        "13_siddharth_joshi_phd_theory.pdf",
    ):
        legit_text, _ = extract_document_text(ROOT / "data" / "resumes" / legitimate_name)
        _, legit_counts = extract_skills(legit_text)
        legit_flagged, legit_detail = detect_keyword_stuffing(
            legit_text, legit_counts, len(legit_text.split())
        )
        assert legit_flagged is False, f"False positive on {legitimate_name}: {legit_detail}"


def test_scoring_ranks_strong_above_weak_and_penalizes_stuffing() -> None:
    jd = load_job_description(ROOT / "data" / "job_description.txt", ROOT / "data" / "jd_config.json")
    samples = [
        ROOT / "data" / "resumes" / "01_arjun_nair_strong_ml.pdf",
        ROOT / "data" / "resumes" / "08_sneha_patel_keyword_stuffer.txt",
        ROOT / "data" / "resumes" / "12_neha_verma_marketing_mgr.docx",
    ]
    parsed = [
        parse_resume_to_model(f"C-{i}", p, *extract_document_text(p), extra_skills=jd.required_skills)
        for i, p in enumerate(samples, start=1)
    ]
    breakdowns, _, _, _ = score_candidates(jd, parsed, disable_embeddings=True)
    strong_score, stuffer_score, mkt_score = [b.total_score for b in breakdowns]

    assert strong_score > stuffer_score
    assert strong_score > mkt_score
    assert breakdowns[1].stuffing_penalty > 0


def test_offline_explainer_fallback_without_key() -> None:
    jd = JDRequirements(
        title="AI Associate",
        raw_text="Python PyTorch NLP RAG",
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
    explainer = CandidateExplainer(api_key="", use_llm=True)
    assert explainer.llm_enabled is False
    exp = explainer.explain(jd, resume, scores[0], classify_tier(scores[0].total_score))
    assert exp.mode == "offline_fallback"
    assert len(exp.interview_questions) >= 1


def test_weights_normalization_and_tfidf_bounds() -> None:
    w = ScoringWeights(
        semantic_similarity=3, tfidf_similarity=1, required_skills=2, preferred_skills=1, experience=1, education=2
    ).normalized()
    total = (
        w.semantic_similarity
        + w.tfidf_similarity
        + w.required_skills
        + w.preferred_skills
        + w.experience
        + w.education
    )
    assert total == pytest.approx(1.0)
    sims = compute_tfidf_scores("python nlp pytorch", ["python nlp", "cooking baking"])
    assert sims[0] > sims[1]
    assert all(0.0 <= s <= 1.0 for s in sims)
