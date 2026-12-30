"""Deterministic extraction of skills, experience, education, and stuffing signals."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

from src.models import EDUCATION_LABELS, EducationLevel, ParsedResume

# Canonical skill -> accepted synonyms / abbreviations
SKILL_ALIASES: dict[str, list[str]] = {
    "python": ["python", "python3", "py"],
    "machine learning": [
        "machine learning",
        "ml",
        "ml engineer",
        "ml fundamentals",
        "supervised learning",
    ],
    "deep learning": ["deep learning", "neural networks", "neural network"],
    "nlp": ["nlp", "natural language processing", "computational linguistics", "text mining"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "transformers": ["transformers", "transformer", "bert", "roberta", "deberta", "hugging face transformers"],
    "hugging face": ["hugging face", "huggingface", "hf"],
    "rag": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "llm": ["llm", "llms", "large language model", "large language models", "open-weight llm", "open-weight llms"],
    "embeddings": ["embeddings", "embedding", "sentence embeddings", "dense retrieval", "bge"],
    "vector database": [
        "vector database",
        "vector databases",
        "vector db",
        "vector store",
        "faiss",
        "chroma",
        "chromadb",
        "qdrant",
        "pinecone",
        "weaviate",
        "milvus",
    ],
    "sql": ["sql", "postgresql", "postgres", "mysql", "sqlite", "bigquery", "snowflake"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "git": ["git", "github", "gitlab"],
    "fastapi": ["fastapi", "fast api"],
    "docker": ["docker", "containerization", "containerized", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "mlflow": ["mlflow"],
    "pytest": ["pytest", "unit testing", "unit tests"],
    "onnx": ["onnx", "onnx runtime", "onnxruntime"],
    "evaluation": ["evaluation", "eval", "benchmark", "benchmarks", "ablation", "ablations", "error analysis"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "gitlab ci", "jenkins"],
    "xgboost": ["xgboost", "lightgbm", "gradient boosting"],
    "computer vision": ["computer vision", "opencv", "yolo", "object detection", "slam"],
    "javascript": ["javascript", "typescript", "react", "next.js", "node.js"],
    "bi": ["power bi", "tableau", "looker"],
    "marketing": ["seo", "sem", "hubspot", "google ads", "copywriting"],
}

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Section headers used to isolate experience from education dates
EDUCATION_HEADERS = re.compile(
    r"^\s*(education|academic background|qualifications|degrees?)\s*$",
    re.IGNORECASE,
)
NON_EDU_HEADERS = re.compile(
    r"^\s*(experience|work experience|employment|projects?|skills|skills\s*&\s*keywords|"
    r"publications?|summary|profile|certifications?|technical areas)\s*$",
    re.IGNORECASE,
)

DATE_RANGE_PATTERN = re.compile(
    r"\b(?P<m1>[A-Za-z]{3,9})\s+(?P<y1>20\d{2}|19\d{2})\s*[-–—to]+\s*"
    r"(?:(?P<m2>[A-Za-z]{3,9})\s+(?P<y2>20\d{2}|19\d{2})|(?P<present>present|current|now))\b",
    re.IGNORECASE,
)

EXPLICIT_YEARS_PATTERN = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+of\s+(?:[\w\s/-]{0,25})?experience\b",
    re.IGNORECASE,
)
EXPLICIT_MONTHS_PATTERN = re.compile(
    r"\b(?P<num>\d+)\s*(?:months?|mos?)\s+of\s+(?:[\w\s/-]{0,25})?(?:experience|internship)\b",
    re.IGNORECASE,
)


def _alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Use non-word boundaries that still behave properly for tokens like "ci/cd" or "c++"
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)


def extract_candidate_name(text: str, file_path: Path) -> str:
    """Infer candidate name from the first clean line, else fallback to filename."""
    for line in text.splitlines()[:5]:
        cleaned = line.strip()
        if not cleaned or "@" in cleaned or "http" in cleaned.lower():
            continue
        if cleaned.lower().startswith(("resume", "curriculum vitae", "cv", "summary")):
            continue
        words = cleaned.split()
        if 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.'-]+$", w) for w in words):
            return " ".join(w.title() if w.isupper() else w for w in words)

    # Fallback: strip numeric prefix and descriptive suffix from filename if needed
    stem = re.sub(r"^\d+[_-]*", "", file_path.stem)
    parts = re.split(r"[_-]+", stem)
    return " ".join(parts[:2]).title() if parts else file_path.stem


def extract_skills(text: str, extra_skills: list[str] | None = None) -> tuple[list[str], dict[str, int]]:
    """Extract normalized skills and raw match counts across the resume text."""
    counts: dict[str, int] = {}
    skills_to_check = dict(SKILL_ALIASES)

    if extra_skills:
        for s in extra_skills:
            key = s.lower().strip()
            if key and key not in skills_to_check:
                skills_to_check[key] = [key]

    for canonical, aliases in skills_to_check.items():
        # Match full alias list; avoid double counting exact overlapping spans per alias
        if canonical == "python":
            # Avoid matching generic "py" unless it stands alone as ".py" is uncommon in text
            target_aliases = ["python", "python3"]
        elif canonical == "hugging face":
            target_aliases = ["hugging face", "huggingface"]
        else:
            target_aliases = aliases

        total_hits = 0
        for alias in target_aliases:
            total_hits += len(_alias_pattern(alias).findall(text))
        if total_hits > 0:
            counts[canonical] = total_hits

    return sorted(counts.keys()), counts


def _strip_education_sections(text: str) -> str:
    """Remove Education section lines so degree years aren't counted as work experience."""
    kept: list[str] = []
    in_education = False
    for line in text.splitlines():
        stripped = line.strip()
        if EDUCATION_HEADERS.match(stripped):
            in_education = True
            continue
        if in_education and NON_EDU_HEADERS.match(stripped):
            in_education = False
        if not in_education:
            kept.append(line)
    return "\n".join(kept)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping (start_month_index, end_month_index) tuples."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def extract_experience(text: str, reference_date: date | None = None) -> tuple[float, str]:
    """Estimate years of work experience via merged date ranges and explicit text claims."""
    ref = reference_date or date(2026, 12, 30)
    work_text = _strip_education_sections(text)

    intervals: list[tuple[int, int]] = []
    for match in DATE_RANGE_PATTERN.finditer(work_text):
        m1_str = match.group("m1").lower()
        if m1_str not in MONTH_MAP:
            continue
        y1 = int(match.group("y1"))
        m1 = MONTH_MAP[m1_str]
        if match.group("present"):
            y2, m2 = ref.year, ref.month
        else:
            m2_str = (match.group("m2") or "").lower()
            if m2_str not in MONTH_MAP:
                continue
            y2 = int(match.group("y2"))
            m2 = MONTH_MAP[m2_str]

        start_idx = y1 * 12 + m1
        end_idx = y2 * 12 + m2 + 1  # inclusive month
        if 0 < end_idx - start_idx <= 480:
            intervals.append((start_idx, end_idx))

    merged = _merge_intervals(intervals)
    date_years = round(sum(end - start for start, end in merged) / 12.0, 1) if merged else 0.0

    stated_years = 0.0
    for m in EXPLICIT_YEARS_PATTERN.finditer(text):
        stated_years = max(stated_years, float(m.group("num")))
    for m in EXPLICIT_MONTHS_PATTERN.finditer(text):
        stated_years = max(stated_years, round(float(m.group("num")) / 12.0, 1))

    if date_years > 0 and stated_years > 0:
        # Prefer conservative value when there is a mismatch, noting both
        best = max(date_years, stated_years) if abs(date_years - stated_years) <= 0.6 else date_years
        return best, f"Date ranges: {date_years:.1f} yrs (stated: {stated_years:.1f} yrs)"
    if date_years > 0:
        return date_years, f"Date ranges: {date_years:.1f} yrs"
    if stated_years > 0:
        return stated_years, f"Stated in text: {stated_years:.1f} yrs"
    return 0.0, "Not detected"


def extract_education(text: str) -> tuple[EducationLevel, str]:
    """Detect highest degree level present in the resume."""
    patterns: list[tuple[EducationLevel, str]] = [
        (EducationLevel.PHD, r"\b(ph\.?d\.?|doctorate|doctor of philosophy)\b"),
        (EducationLevel.MASTERS, r"\b(m\.?s\.?\b|m\.?tech|m\.?sc\.?|master'?s|mba|m\.?eng)\b"),
        (EducationLevel.BACHELORS, r"\b(b\.?tech|b\.?e\.?\b|b\.?sc\.?|b\.?a\.?\b|bachelor'?s|b\.?s\.?\b)\b"),
        (EducationLevel.DIPLOMA, r"\b(diploma|polytechnic|associate degree)\b"),
    ]
    for level, pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return level, EDUCATION_LABELS[level]
    return EducationLevel.UNKNOWN, EDUCATION_LABELS[EducationLevel.UNKNOWN]


def detect_keyword_stuffing(
    text: str,
    skill_counts: dict[str, int],
    word_count: int,
) -> tuple[bool, str]:
    """Flag resumes exhibiting suspicious repeated keyword bursts or extreme density."""
    if word_count == 0:
        return False, ""

    # 1. Check immediate consecutive repetition (e.g., "Python Python Python")
    words = re.findall(r"[A-Za-z][A-Za-z0-9+#./-]*", text.lower())
    consecutive_repeats: Counter[str] = Counter()
    for i in range(1, len(words)):
        if words[i] == words[i - 1] and len(words[i]) >= 2:
            consecutive_repeats[words[i]] += 1

    # 2. Check extreme repetition of individual technical skills (6+ occurrences across >=4 skills)
    # Mentioning a core skill 3-5 times (summary + 2 bullets + skills) is normal in short AI resumes.
    extreme_skills = {k: v for k, v in skill_counts.items() if v >= 6}
    total_skill_hits = sum(skill_counts.values())
    density = total_skill_hits / max(word_count, 1)

    reasons: list[str] = []
    if len(consecutive_repeats) >= 3:
        top = ", ".join(f"{w} ({c + 1}x)" for w, c in consecutive_repeats.most_common(5))
        reasons.append(f"adjacent duplicates [{top}]")
    if len(extreme_skills) >= 4:
        top = ", ".join(
            f"{k} ({v}x)" for k, v in sorted(extreme_skills.items(), key=lambda x: -x[1])[:5]
        )
        reasons.append(f"extreme repeated skills [{top}]")
    if density >= 0.40 and total_skill_hits >= 20:
        reasons.append(f"extreme skill-keyword density ({density:.0%})")

    if reasons:
        return True, "Keyword stuffing detected: " + "; ".join(reasons)
    return False, ""


def parse_resume_to_model(
    candidate_id: str,
    file_path: Path,
    raw_text: str,
    parse_warnings: list[str],
    extra_skills: list[str] | None = None,
) -> ParsedResume:
    """Build a structured ParsedResume from normalized resume text."""
    word_count = len(raw_text.split())
    name = extract_candidate_name(raw_text, file_path)
    skills, skill_counts = extract_skills(raw_text, extra_skills=extra_skills)
    years, exp_evidence = extract_experience(raw_text)
    edu_level, edu_label = extract_education(raw_text)
    stuffed, stuffed_detail = detect_keyword_stuffing(raw_text, skill_counts, word_count)

    return ParsedResume(
        candidate_id=candidate_id,
        candidate_name=name,
        file_path=str(file_path),
        file_name=file_path.name,
        file_type=file_path.suffix.lower().lstrip("."),
        raw_text=raw_text,
        word_count=word_count,
        skills=skills,
        years_experience=years,
        experience_evidence=exp_evidence,
        education_level=edu_level,
        education_label=edu_label,
        keyword_stuffing_flag=stuffed,
        keyword_stuffing_detail=stuffed_detail,
        parse_warnings=parse_warnings,
    )
