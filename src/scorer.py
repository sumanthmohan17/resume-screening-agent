"""Hybrid NLP scoring engine: TF-IDF + dense embeddings + structured rubric + ablation."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.models import (
    EducationLevel,
    JDRequirements,
    ParsedResume,
    ScoreBreakdown,
    ScoringWeights,
)

logger = logging.getLogger(__name__)

STUFFING_PENALTY_POINTS = 25.0

# Fixed, corpus-independent calibration bounds for combining heterogeneous similarity scales.
# Raw cosine similarities are always preserved in ScoreBreakdown for full transparency.
BGE_SIM_FLOOR = 0.55
BGE_SIM_CEIL = 0.88
TFIDF_SIM_CEIL = 0.25


def calibrate_semantic_similarity(raw_cos: float) -> float:
    """Rescale BGE-small cosine similarity to counter known dense-encoder anisotropy."""
    return max(0.0, min(1.0, (raw_cos - BGE_SIM_FLOOR) / (BGE_SIM_CEIL - BGE_SIM_FLOOR)))


def calibrate_tfidf_similarity(raw_cos: float) -> float:
    """Rescale 1-2 gram TF-IDF cosine similarity (typically 0.0-0.25 on JD vs resume pairs)."""
    return max(0.0, min(1.0, raw_cos / TFIDF_SIM_CEIL))

_EDU_NAME_TO_LEVEL: dict[str, EducationLevel] = {
    "diploma": EducationLevel.DIPLOMA,
    "bachelors": EducationLevel.BACHELORS,
    "bachelor": EducationLevel.BACHELORS,
    "masters": EducationLevel.MASTERS,
    "master": EducationLevel.MASTERS,
    "phd": EducationLevel.PHD,
}


def compute_tfidf_scores(jd_text: str, resume_texts: Sequence[str]) -> list[float]:
    """Compute lexical cosine similarity between JD and each resume using TF-IDF (1-2 grams)."""
    if not resume_texts:
        return []
    safe_docs = [t if t.strip() else " " for t in resume_texts]
    corpus = [jd_text, *safe_docs]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=False,  # Keep raw TF so ablation reveals keyword-stuffing vulnerability
        min_df=1,
    )
    matrix = vectorizer.fit_transform(corpus)
    jd_vec = matrix[0:1]
    res_vecs = matrix[1:]
    sims = cosine_similarity(jd_vec, res_vecs).flatten()
    return [float(max(0.0, min(1.0, s))) for s in sims]


def compute_semantic_scores(
    jd_text: str,
    resume_texts: Sequence[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> tuple[list[float], str]:
    """Compute dense semantic cosine similarity using fastembed ONNX embeddings.

    Returns (scores, backend_label). Falls back gracefully to TF-IDF if the embedding
    model cannot be loaded (e.g. offline environment with no cached weights).
    """
    if not resume_texts:
        return [], model_name
    try:
        from fastembed import TextEmbedding

        embedder = TextEmbedding(model_name=model_name)
        safe_docs = [t if t.strip() else "empty document" for t in resume_texts]
        vectors = list(embedder.embed([jd_text, *safe_docs]))
        jd_vec = np.asarray(vectors[0], dtype=np.float32)
        jd_norm = np.linalg.norm(jd_vec) + 1e-12

        scores: list[float] = []
        for vec in vectors[1:]:
            arr = np.asarray(vec, dtype=np.float32)
            cos = float(np.dot(jd_vec, arr) / (jd_norm * (np.linalg.norm(arr) + 1e-12)))
            scores.append(max(0.0, min(1.0, cos)))
        return scores, model_name
    except Exception as exc:
        logger.warning(
            "Embedding model '%s' unavailable (%s). Falling back to TF-IDF scores.",
            model_name,
            exc,
        )
        return compute_tfidf_scores(jd_text, resume_texts), "tfidf-fallback"


def _score_education(candidate_level: EducationLevel, preferred_label: str) -> float:
    target = _EDU_NAME_TO_LEVEL.get(preferred_label.lower().strip(), EducationLevel.BACHELORS)
    if candidate_level == EducationLevel.UNKNOWN:
        return 0.0
    if candidate_level >= target:
        return 1.0
    if candidate_level == target - 1:
        return 0.85  # e.g. Bachelor's when Master's is preferred
    if candidate_level >= EducationLevel.BACHELORS:
        return 0.70
    return 0.40


def _score_experience(years: float, min_years: float) -> float:
    if min_years <= 0:
        return 1.0 if years > 0 else 0.5
    if years >= min_years:
        return 1.0
    return max(0.0, min(1.0, years / min_years))


def classify_tier(score: float) -> str:
    if score >= 72.0:
        return "Strong Fit"
    if score >= 58.0:
        return "Good Fit"
    if score >= 42.0:
        return "Partial Fit"
    return "Low Fit"


def _rank_indices(values: Sequence[float]) -> list[int]:
    """Return 1-based ranks aligned with the original list order (ties share best rank order)."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0] * len(values)
    for pos, idx in enumerate(order, start=1):
        ranks[idx] = pos
    return ranks


def score_candidates(
    jd: JDRequirements,
    resumes: Sequence[ParsedResume],
    weights: ScoringWeights | None = None,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    disable_embeddings: bool = False,
) -> tuple[list[ScoreBreakdown], list[int], list[int], str]:
    """Score every candidate across all signals and return breakdowns + ablation ranks."""
    w = (weights or ScoringWeights()).normalized()
    texts = [r.raw_text for r in resumes]

    tfidf_scores = compute_tfidf_scores(jd.raw_text, texts)
    if disable_embeddings:
        semantic_scores = list(tfidf_scores)
        embed_label = "disabled (tfidf-only)"
    else:
        semantic_scores, embed_label = compute_semantic_scores(jd.raw_text, texts, embedding_model)

    req_set = jd.required_skills
    pref_set = jd.preferred_skills

    breakdowns: list[ScoreBreakdown] = []
    for resume, tfidf_sim, sem_sim in zip(resumes, tfidf_scores, semantic_scores):
        skill_set = set(resume.skills)
        matched_req = [s for s in req_set if s in skill_set]
        missing_req = [s for s in req_set if s not in skill_set]
        matched_pref = [s for s in pref_set if s in skill_set]
        missing_pref = [s for s in pref_set if s not in skill_set]

        req_ratio = (len(matched_req) / len(req_set)) if req_set else sem_sim
        pref_ratio = (len(matched_pref) / len(pref_set)) if pref_set else 0.0
        exp_score = _score_experience(resume.years_experience, jd.min_years_experience)
        edu_score = _score_education(resume.education_level, jd.preferred_education)

        if embed_label == "disabled (tfidf-only)" or embed_label == "tfidf-fallback":
            sem_effective = calibrate_tfidf_similarity(sem_sim)
        else:
            sem_effective = calibrate_semantic_similarity(sem_sim)
        tfidf_effective = calibrate_tfidf_similarity(tfidf_sim)

        raw_weighted = (
            w.semantic_similarity * sem_effective
            + w.tfidf_similarity * tfidf_effective
            + w.required_skills * req_ratio
            + w.preferred_skills * pref_ratio
            + w.experience * exp_score
            + w.education * edu_score
        ) * 100.0

        penalty = STUFFING_PENALTY_POINTS if resume.keyword_stuffing_flag else 0.0
        total = round(max(0.0, min(100.0, raw_weighted - penalty)), 2)

        breakdowns.append(
            ScoreBreakdown(
                semantic_similarity=round(sem_sim, 4),
                tfidf_similarity=round(tfidf_sim, 4),
                required_skill_ratio=round(req_ratio, 4),
                preferred_skill_ratio=round(pref_ratio, 4),
                experience_score=round(exp_score, 4),
                education_score=round(edu_score, 4),
                stuffing_penalty=penalty,
                total_score=total,
                matched_required_skills=matched_req,
                missing_required_skills=missing_req,
                matched_preferred_skills=matched_pref,
                missing_preferred_skills=missing_pref,
            )
        )

    tfidf_ranks = _rank_indices(tfidf_scores)
    semantic_ranks = _rank_indices(semantic_scores)
    return breakdowns, tfidf_ranks, semantic_ranks, embed_label
