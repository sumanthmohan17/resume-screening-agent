"""Document parsing utilities for .pdf, .docx, .txt, and .md files."""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from src.models import JDRequirements, ScoringWeights

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive blank lines while preserving structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines down to 1 blank line
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines))
    return collapsed.strip()


def _read_pdf(path: Path) -> tuple[str, list[str]]:
    warnings: list[str] = []
    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
            pages.append(page_text)
        except Exception as exc:
            warnings.append(f"PDF page {idx + 1} extraction error: {exc}")
    combined = "\n\n".join(pages)
    if not combined.strip():
        warnings.append("PDF produced empty text (may be scanned/image-only; OCR not enabled).")
    return combined, warnings


def _read_docx(path: Path) -> tuple[str, list[str]]:
    doc = Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    # Also extract text from tables (common in two-column resume templates)
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))
    return "\n".join(parts), []


def _read_text(path: Path) -> tuple[str, list[str]]:
    warnings: list[str] = []
    try:
        return path.read_text(encoding="utf-8"), warnings
    except UnicodeDecodeError:
        warnings.append("Non-UTF-8 encoding detected; decoded with latin-1 fallback.")
        return path.read_text(encoding="latin-1", errors="replace"), warnings


def extract_document_text(path: Path) -> tuple[str, list[str]]:
    """Extract normalized plain text and any non-fatal warnings from a resume file."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}' for {path.name}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    warnings: list[str] = []
    try:
        if ext == ".pdf":
            raw, file_warnings = _read_pdf(path)
        elif ext == ".docx":
            raw, file_warnings = _read_docx(path)
        else:
            raw, file_warnings = _read_text(path)
        warnings.extend(file_warnings)
    except Exception as exc:
        warnings.append(f"Failed to parse {path.name}: {exc}")
        return "", warnings

    normalized = normalize_text(raw)
    if not normalized and not warnings:
        warnings.append("Document is empty after text normalization.")
    return normalized, warnings


def load_resume_files(resumes_dir: Path) -> list[Path]:
    """Return sorted list of supported resume files in the target directory."""
    if not resumes_dir.exists() or not resumes_dir.is_dir():
        raise FileNotFoundError(f"Resumes directory not found: {resumes_dir}")
    files = [
        p
        for p in sorted(resumes_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(
            f"No supported resume files ({sorted(SUPPORTED_EXTENSIONS)}) found in {resumes_dir}"
        )
    return files


def load_job_description(jd_path: Path, jd_config_path: Path | None = None) -> JDRequirements:
    """Load raw JD text and optional structured JSON criteria."""
    if not jd_path.exists():
        raise FileNotFoundError(f"Job description file not found: {jd_path}")
    raw_text, _ = extract_document_text(jd_path)
    if not raw_text:
        raise ValueError(f"Job description file is empty: {jd_path}")

    if jd_config_path and jd_config_path.exists():
        cfg = json.loads(jd_config_path.read_text(encoding="utf-8"))
        return JDRequirements(
            title=cfg.get("title", jd_path.stem.replace("_", " ").title()),
            raw_text=raw_text,
            required_skills=[s.lower().strip() for s in cfg.get("required_skills", [])],
            preferred_skills=[s.lower().strip() for s in cfg.get("preferred_skills", [])],
            min_years_experience=float(cfg.get("min_years_experience", 0.0)),
            preferred_education=str(cfg.get("preferred_education", "bachelors")).lower(),
            domain_keywords=[k.lower().strip() for k in cfg.get("domain_keywords", [])],
        )

    # Lightweight fallback when only a plain JD text file is provided
    first_line = raw_text.splitlines()[0]
    title = re.sub(r"^job\s*title\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
    return JDRequirements(title=title or "Target Role", raw_text=raw_text)


def load_weights(weights_path: Path | None = None) -> ScoringWeights:
    """Load custom scoring weights from JSON, or return normalized defaults."""
    if weights_path is None:
        return ScoringWeights().normalized()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights config file not found: {weights_path}")
    data = json.loads(weights_path.read_text(encoding="utf-8"))
    return ScoringWeights(**data).normalized()
