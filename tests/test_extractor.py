"""Unit tests for skill extraction, experience dates, education, and stuffing checks."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.extractor import (
    detect_keyword_stuffing,
    extract_candidate_name,
    extract_education,
    extract_experience,
    extract_skills,
)
from src.models import EducationLevel
from src.parser import extract_document_text

ROOT = Path(__file__).resolve().parent.parent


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


def test_ml_alias_excludes_html_xml_yaml() -> None:
    skills, _ = extract_skills("Built pages using HTML, XML, and YAML configs.")
    assert "machine learning" not in skills

    ml_skills, _ = extract_skills("Applied ML engineer shipping NLP pipelines.")
    assert "machine learning" in ml_skills


def test_extra_skills_from_custom_jd() -> None:
    skills, _ = extract_skills("Hands-on Rust and GraphQL backend systems.", extra_skills=["rust", "graphql"])
    assert "rust" in skills
    assert "graphql" in skills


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


def test_experience_present_keyword_and_explicit_months() -> None:
    ongoing = "EXPERIENCE\nAI Intern (Jan 2026 - Present)\nEDUCATION\nB.Tech (2022 - 2026)"
    years, _ = extract_experience(ongoing, reference_date=date(2026, 12, 30))
    assert years == pytest.approx(1.0, abs=0.1)

    explicit = "Completed 10 months of internship working on NLP models."
    exp_years, exp_ev = extract_experience(explicit)
    assert exp_years == pytest.approx(0.8, abs=0.1)
    assert "Stated in text" in exp_ev


def test_education_detection() -> None:
    assert extract_education("Ph.D. in Computer Science")[0] == EducationLevel.PHD
    assert extract_education("M.Tech in AI")[0] == EducationLevel.MASTERS
    assert extract_education("B.Tech in CSE")[0] == EducationLevel.BACHELORS
    assert extract_education("Diploma in Web Design")[0] == EducationLevel.DIPLOMA
    assert extract_education("High school certificate")[0] == EducationLevel.UNKNOWN


def test_candidate_name_extraction_and_filename_fallback() -> None:
    assert extract_candidate_name("PRIYA MENON\npriya@example.com", Path("02_priya_menon.docx")) == "Priya Menon"
    assert extract_candidate_name("Resume\nuser@example.com", Path("09_dev_bhattacharya_cv.docx")) == "Dev Bhattacharya"


def test_keyword_stuffing_flags_adversarial_without_false_positives() -> None:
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
