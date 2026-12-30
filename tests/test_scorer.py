"""Unit tests for TF-IDF scoring, calibration, penalties, tiers, and weights."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.extractor import parse_resume_to_model
from src.models import ScoringWeights
from src.parser import extract_document_text, load_job_description, load_weights
from src.scorer import (
    BGE_SIM_CEIL,
    BGE_SIM_FLOOR,
    TFIDF_SIM_CEIL,
    calibrate_semantic_similarity,
    calibrate_tfidf_similarity,
    classify_tier,
    compute_tfidf_scores,
    score_candidates,
)

ROOT = Path(__file__).resolve().parent.parent


def test_weights_normalization_and_invalid_sum() -> None:
    w = ScoringWeights(
        semantic_similarity=3,
        tfidf_similarity=1,
        required_skills=2,
        preferred_skills=1,
        experience=1,
        education=2,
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

    with pytest.raises(ValueError, match="positive"):
        ScoringWeights(
            semantic_similarity=0,
            tfidf_similarity=0,
            required_skills=0,
            preferred_skills=0,
            experience=0,
            education=0,
        ).normalized()


def test_similarity_calibration_bounds() -> None:
    assert calibrate_semantic_similarity(0.10) == 0.0
    assert calibrate_semantic_similarity(BGE_SIM_FLOOR) == 0.0
    assert calibrate_semantic_similarity(BGE_SIM_CEIL) == 1.0
    assert calibrate_semantic_similarity(0.99) == 1.0
    mid = calibrate_semantic_similarity((BGE_SIM_FLOOR + BGE_SIM_CEIL) / 2)
    assert mid == pytest.approx(0.5)

    assert calibrate_tfidf_similarity(-0.1) == 0.0
    assert calibrate_tfidf_similarity(TFIDF_SIM_CEIL) == 1.0
    assert calibrate_tfidf_similarity(0.5) == 1.0


def test_tfidf_similarity_ordering_and_empty_input() -> None:
    assert compute_tfidf_scores("python nlp", []) == []
    sims = compute_tfidf_scores("python nlp pytorch", ["python nlp", "cooking baking"])
    assert sims[0] > sims[1]
    assert all(0.0 <= s <= 1.0 for s in sims)


def test_tier_boundaries() -> None:
    assert classify_tier(72.0) == "Strong Fit"
    assert classify_tier(71.9) == "Good Fit"
    assert classify_tier(58.0) == "Good Fit"
    assert classify_tier(57.9) == "Partial Fit"
    assert classify_tier(42.0) == "Partial Fit"
    assert classify_tier(41.9) == "Low Fit"


def test_scoring_ranks_strong_above_stuffer_and_unrelated() -> None:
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
    breakdowns, tfidf_ranks, _, embed_label = score_candidates(jd, parsed, disable_embeddings=True)
    strong_score, stuffer_score, mkt_score = [b.total_score for b in breakdowns]

    assert embed_label == "disabled (tfidf-only)"
    assert strong_score > stuffer_score
    assert strong_score > mkt_score
    assert breakdowns[1].stuffing_penalty == 25.0
    assert sorted(tfidf_ranks) == [1, 2, 3]


def test_load_weights_from_json_and_missing(tmp_path: Path) -> None:
    default_w = load_weights(None)
    assert default_w.semantic_similarity == pytest.approx(0.30)

    custom_file = tmp_path / "weights.json"
    custom_file.write_text(
        '{"semantic_similarity": 2, "tfidf_similarity": 1, "required_skills": 2, '
        '"preferred_skills": 1, "experience": 1, "education": 1}',
        encoding="utf-8",
    )
    loaded = load_weights(custom_file)
    assert loaded.semantic_similarity == pytest.approx(0.25)

    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "does_not_exist.json")


def test_ir_evaluation_metrics() -> None:
    from scripts.evaluate_ranking import ndcg_at_k, precision_at_k, spearman_correlation

    assert ndcg_at_k([3, 2, 1, 0], [3, 2, 1, 0], k=3) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0, 0], [3, 2, 1], k=3) == pytest.approx(0.0)
    assert precision_at_k([3, 2, 0, 1, 2], k=5, threshold=2) == pytest.approx(0.6)
    assert spearman_correlation([4.0, 3.0, 2.0, 1.0], [3, 2, 1, 0]) == pytest.approx(1.0)
    assert spearman_correlation([1.0, 2.0, 3.0, 4.0], [3, 2, 1, 0]) == pytest.approx(-1.0)
