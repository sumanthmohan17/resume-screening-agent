"""Unit tests for document parsing and job description loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document

from src.parser import (
    extract_document_text,
    load_job_description,
    load_resume_files,
    normalize_text,
)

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


def test_parse_docx_table() -> None:
    docx_path = Path("tests/_tmp_table_test.docx")
    try:
        doc = Document()
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Jane Doe"
        table.cell(0, 1).text = "Python, PyTorch, FastAPI"
        doc.save(str(docx_path))

        text, warnings = extract_document_text(docx_path)
        assert "Jane Doe" in text
        assert "PyTorch" in text
        assert warnings == []
    finally:
        if docx_path.exists():
            docx_path.unlink()


def test_parse_markdown_and_latin1_fallback(tmp_path: Path) -> None:
    md_path = tmp_path / "candidate.md"
    md_path.write_text("# Alex Roy\n\nPython & PyTorch\n", encoding="utf-8")
    md_text, md_warnings = extract_document_text(md_path)
    assert "Alex Roy" in md_text
    assert md_warnings == []

    latin_path = tmp_path / "latin1.txt"
    latin_path.write_bytes("Ren\xe9 Laurent\nPython developer".encode("latin-1"))
    latin_text, latin_warnings = extract_document_text(latin_path)
    assert "Laurent" in latin_text
    assert any("latin-1" in w for w in latin_warnings)


def test_empty_and_corrupt_files_warn_gracefully(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n  ", encoding="utf-8")
    text, warnings = extract_document_text(empty)
    assert text == ""
    assert any("empty" in w.lower() for w in warnings)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf binary")
    pdf_text, pdf_warnings = extract_document_text(corrupt_pdf)
    assert pdf_text == ""
    assert any("Failed to parse" in w for w in pdf_warnings)


def test_unsupported_format_raises(tmp_path: Path) -> None:
    bad = tmp_path / "resume.xyz"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_document_text(bad)


def test_normalize_text_collapses_whitespace() -> None:
    raw = "Line 1\r\n\r\n\r\n\r\n   Line   2\t\twith   gaps\x00\n"
    cleaned = normalize_text(raw)
    assert cleaned == "Line 1\n\nLine 2 with gaps"


def test_load_resume_files_and_jd_fallback(tmp_path: Path) -> None:
    files = load_resume_files(ROOT / "data" / "resumes")
    assert len(files) == 14

    empty_dir = tmp_path / "empty_resumes"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_resume_files(empty_dir)

    jd_path = tmp_path / "plain_jd.txt"
    jd_path.write_text("Job Title: ML Intern\nMust know Python and SQL.", encoding="utf-8")
    jd = load_job_description(jd_path)
    assert jd.title == "ML Intern"
    assert jd.required_skills == []
