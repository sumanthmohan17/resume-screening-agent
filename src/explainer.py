"""Groq LLM explanation layer with retry logic and deterministic offline fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import time

from src.models import (
    CandidateExplanation,
    JDRequirements,
    ParsedResume,
    ScoreBreakdown,
)

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You are an objective, evidence-based technical recruiter and AI research hiring assistant.
Your job is to explain a candidate's fit for a role ONLY using the provided resume excerpt, job description, and pre-computed NLP score breakdown.

Rules:
1. Do NOT invent skills, years of experience, employers, degrees, or scores that are not in the input.
2. Reference concrete evidence from the resume excerpt and the exact matched/missing skills provided.
3. Explicitly note any keyword-stuffing flags or parsing warnings if present.
4. Keep your tone fair, neutral, and concise. Avoid protected-attribute assumptions.
5. Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra prose):
{
  "summary": "2-3 crisp sentences explaining why this candidate received their score and tier.",
  "strengths": ["up to 3 concrete evidence-backed strengths"],
  "gaps": ["up to 3 concrete missing requirements or uncertainties"],
  "risk_flags": ["empty list if none; otherwise stuffing, missing dates, domain mismatch, etc."],
  "interview_questions": ["2 targeted follow-up questions to verify fit or probe gaps"]
}
"""


def _is_usable_api_key(api_key: str | None) -> bool:
    if not api_key:
        return False
    cleaned = api_key.strip()
    if not cleaned:
        return False
    placeholders = {"your_groq_api_key_here", "replace_me", "changeme", "xxx"}
    return cleaned.lower() not in placeholders


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    # Extract outermost JSON object if model prepended/appended brief text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def build_offline_explanation(
    jd: JDRequirements,
    resume: ParsedResume,
    scores: ScoreBreakdown,
    tier: str,
) -> CandidateExplanation:
    """Produce a grounded deterministic explanation when no LLM API key is available."""
    req_matched = scores.matched_required_skills
    req_missing = scores.missing_required_skills
    pref_matched = scores.matched_preferred_skills

    summary = (
        f"{resume.candidate_name} scored {scores.total_score:.1f}/100 ({tier}) for {jd.title}. "
        f"Semantic similarity is {scores.semantic_similarity:.2f}, lexical TF-IDF is "
        f"{scores.tfidf_similarity:.2f}, and {len(req_matched)}/{len(req_matched) + len(req_missing)} "
        f"required skills were detected ({resume.years_experience:.1f} yrs exp, {resume.education_label})."
    )

    strengths: list[str] = []
    if req_matched:
        strengths.append(f"Matched required skills: {', '.join(req_matched[:6])}.")
    if pref_matched:
        strengths.append(f"Matched preferred skills: {', '.join(pref_matched[:5])}.")
    if resume.years_experience >= jd.min_years_experience and jd.min_years_experience > 0:
        strengths.append(
            f"Meets experience threshold ({resume.years_experience:.1f} yrs vs {jd.min_years_experience:.1f} yrs min)."
        )
    if not strengths:
        strengths.append("Limited direct skill overlap with the target role requirements.")

    gaps: list[str] = []
    if req_missing:
        gaps.append(f"Missing required skills: {', '.join(req_missing[:6])}.")
    if resume.years_experience < jd.min_years_experience:
        gaps.append(
            f"Below target experience ({resume.years_experience:.1f} yrs vs {jd.min_years_experience:.1f} yrs min)."
        )
    if scores.education_score < 0.85:
        gaps.append(f"Education level ({resume.education_label}) is below preferred ({jd.preferred_education.title()}).")
    if not gaps:
        gaps.append("No major required-skill gaps detected in automated screening.")

    risk_flags: list[str] = []
    if resume.keyword_stuffing_flag:
        risk_flags.append(f"{resume.keyword_stuffing_detail} (penalty: -{scores.stuffing_penalty:.0f} pts).")
    if resume.parse_warnings:
        risk_flags.extend(resume.parse_warnings)

    questions: list[str] = []
    if req_missing:
        questions.append(
            f"Can you share hands-on experience or projects involving {req_missing[0]}"
            + (f" or {req_missing[1]}?" if len(req_missing) > 1 else "?")
        )
    if req_matched:
        questions.append(
            f"Walk through a real project where you applied {req_matched[0]} and how you measured results."
        )
    else:
        questions.append("What relevant self-directed projects demonstrate readiness for an NLP/LLM research role?")

    return CandidateExplanation(
        mode="offline_fallback",
        model_used="deterministic-template",
        summary=summary,
        strengths=strengths[:3],
        gaps=gaps[:3],
        risk_flags=risk_flags,
        interview_questions=questions[:2],
    )


class CandidateExplainer:
    """Generates candidate explanations via Groq API, falling back offline seamlessly."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        use_llm: bool = True,
        min_interval_seconds: float = 2.5,
        max_retries: int = 4,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
        self.model = (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self._last_call_ts = 0.0
        self.client = None
        self.llm_enabled = False
        self.fallback_reason: str | None = None

        if not use_llm:
            self.fallback_reason = "LLM disabled via --no-llm flag."
        elif not _is_usable_api_key(resolved_key):
            self.fallback_reason = (
                "GROQ_API_KEY not set — running in offline fallback mode. "
                "Add GROQ_API_KEY to .env for full Groq LLM reasoning."
            )
        else:
            try:
                from groq import Groq

                self.client = Groq(api_key=resolved_key.strip())
                self.llm_enabled = True
            except Exception as exc:
                self.fallback_reason = f"Failed to initialize Groq client: {exc}"

    def _build_user_prompt(
        self,
        jd: JDRequirements,
        resume: ParsedResume,
        scores: ScoreBreakdown,
        tier: str,
    ) -> str:
        # Trim excerpt to keep prompts comfortably within free-tier TPM limits
        excerpt = resume.raw_text[:2200]
        payload = {
            "role": jd.title,
            "min_years_experience": jd.min_years_experience,
            "preferred_education": jd.preferred_education,
            "candidate_name": resume.candidate_name,
            "file_name": resume.file_name,
            "detected_years_experience": resume.years_experience,
            "experience_evidence": resume.experience_evidence,
            "education_label": resume.education_label,
            "keyword_stuffing_flag": resume.keyword_stuffing_flag,
            "keyword_stuffing_detail": resume.keyword_stuffing_detail,
            "parse_warnings": resume.parse_warnings,
            "computed_tier": tier,
            "computed_scores": {
                "total_score_0_100": scores.total_score,
                "semantic_similarity_0_1": scores.semantic_similarity,
                "tfidf_similarity_0_1": scores.tfidf_similarity,
                "matched_required_skills": scores.matched_required_skills,
                "missing_required_skills": scores.missing_required_skills,
                "matched_preferred_skills": scores.matched_preferred_skills,
                "stuffing_penalty_points": scores.stuffing_penalty,
            },
            "resume_excerpt": excerpt,
        }
        return "Evaluate this candidate using ONLY the JSON context below:\n" + json.dumps(
            payload, ensure_ascii=False, indent=2
        )

    def explain(
        self,
        jd: JDRequirements,
        resume: ParsedResume,
        scores: ScoreBreakdown,
        tier: str,
    ) -> CandidateExplanation:
        if not self.llm_enabled or self.client is None:
            return build_offline_explanation(jd, resume, scores, tier)

        user_prompt = self._build_user_prompt(jd, resume, scores, tier)
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)

            try:
                self._last_call_ts = time.monotonic()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=1500,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or ""
                parsed = json.loads(_strip_code_fences(content))
                return CandidateExplanation(
                    mode="groq_llm",
                    model_used=self.model,
                    summary=str(parsed.get("summary", "")).strip() or "No summary returned.",
                    strengths=[str(x).strip() for x in parsed.get("strengths", [])][:3],
                    gaps=[str(x).strip() for x in parsed.get("gaps", [])][:3],
                    risk_flags=[str(x).strip() for x in parsed.get("risk_flags", [])][:4],
                    interview_questions=[str(x).strip() for x in parsed.get("interview_questions", [])][:2],
                )
            except Exception as exc:
                last_error = exc
                wait = min(8.0, 1.5 * (2 ** (attempt - 1)))
                logger.warning(
                    "Groq call failed for %s (attempt %d/%d): %s. Retrying in %.1fs...",
                    resume.candidate_name,
                    attempt,
                    self.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        logger.warning(
            "Falling back to offline explanation for %s after Groq errors: %s",
            resume.candidate_name,
            last_error,
        )
        fallback = build_offline_explanation(jd, resume, scores, tier)
        fallback.risk_flags.append(f"LLM unavailable during run ({type(last_error).__name__}); used offline fallback.")
        return fallback
