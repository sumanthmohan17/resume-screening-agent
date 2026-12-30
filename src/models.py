"""Typed data models for the Resume Screening Agent pipeline."""

from __future__ import annotations

from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, Field


class EducationLevel(IntEnum):
    """Ordinal encoding for highest detected degree level."""

    UNKNOWN = 0
    DIPLOMA = 1
    BACHELORS = 2
    MASTERS = 3
    PHD = 4


EDUCATION_LABELS: dict[EducationLevel, str] = {
    EducationLevel.UNKNOWN: "Not specified",
    EducationLevel.DIPLOMA: "Diploma / Associate",
    EducationLevel.BACHELORS: "Bachelor's",
    EducationLevel.MASTERS: "Master's",
    EducationLevel.PHD: "PhD",
}


class JDRequirements(BaseModel):
    """Structured job description criteria alongside full JD text."""

    title: str
    raw_text: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_years_experience: float = 0.0
    preferred_education: str = "bachelors"
    domain_keywords: list[str] = Field(default_factory=list)


class ScoringWeights(BaseModel):
    """Normalized component weights used to compute final candidate score."""

    semantic_similarity: float = 0.30
    tfidf_similarity: float = 0.15
    required_skills: float = 0.25
    preferred_skills: float = 0.10
    experience: float = 0.12
    education: float = 0.08

    def normalized(self) -> "ScoringWeights":
        total = (
            self.semantic_similarity
            + self.tfidf_similarity
            + self.required_skills
            + self.preferred_skills
            + self.experience
            + self.education
        )
        if total <= 0:
            raise ValueError("Scoring weights must sum to a positive value.")
        return ScoringWeights(
            semantic_similarity=self.semantic_similarity / total,
            tfidf_similarity=self.tfidf_similarity / total,
            required_skills=self.required_skills / total,
            preferred_skills=self.preferred_skills / total,
            experience=self.experience / total,
            education=self.education / total,
        )


class ParsedResume(BaseModel):
    """Parsed resume text and deterministically extracted structured fields."""

    candidate_id: str
    candidate_name: str
    file_path: str
    file_name: str
    file_type: str
    raw_text: str
    word_count: int
    skills: list[str] = Field(default_factory=list)
    years_experience: float = 0.0
    experience_evidence: str = "Not detected"
    education_level: EducationLevel = EducationLevel.UNKNOWN
    education_label: str = "Not specified"
    keyword_stuffing_flag: bool = False
    keyword_stuffing_detail: str = ""
    parse_warnings: list[str] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """All normalized [0..1] component scores plus final [0..100] score."""

    semantic_similarity: float = Field(ge=0.0, le=1.0)
    tfidf_similarity: float = Field(ge=0.0, le=1.0)
    required_skill_ratio: float = Field(ge=0.0, le=1.0)
    preferred_skill_ratio: float = Field(ge=0.0, le=1.0)
    experience_score: float = Field(ge=0.0, le=1.0)
    education_score: float = Field(ge=0.0, le=1.0)
    stuffing_penalty: float = Field(ge=0.0, le=30.0, default=0.0)
    total_score: float = Field(ge=0.0, le=100.0)
    matched_required_skills: list[str] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    matched_preferred_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)


class CandidateExplanation(BaseModel):
    """Grounded recruiter brief produced by Groq LLM or offline fallback."""

    mode: Literal["groq_llm", "offline_fallback"]
    model_used: str
    summary: str
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    interview_questions: list[str] = Field(default_factory=list)


class CandidateResult(BaseModel):
    """Final ranked record for one candidate including rank-ablation fields."""

    rank: int
    hybrid_score: float
    tfidf_rank: int
    semantic_rank: int
    candidate_id: str
    candidate_name: str
    file_name: str
    file_type: str
    word_count: int
    years_experience: float
    experience_evidence: str
    education_label: str
    keyword_stuffing_flag: bool
    keyword_stuffing_detail: str
    tier: Literal["Strong Fit", "Good Fit", "Partial Fit", "Low Fit"]
    scores: ScoreBreakdown
    explanation: CandidateExplanation
    parse_warnings: list[str] = Field(default_factory=list)
