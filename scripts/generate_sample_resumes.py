"""Generate 14 realistic synthetic resumes across .txt, .docx, and .pdf formats.

All candidates, emails, phones, and organizations are completely fictional.
Includes deliberate edge cases for ablation testing:
- Strong direct matches
- Career-switcher / synonym-heavy semantic match (tests dense embeddings vs TF-IDF)
- Keyword-stuffing adversarial sample (tests stuffing detector & penalty)
- Academic PhD fit vs industry MLOps fit
- Domain mismatch (Computer Vision / Robotics)
- Non-technical / unrelated profiles
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "data" / "resumes"


ResumeSpec = dict[str, str]

RESUMES: list[dict[str, str]] = [
    {
        "filename": "01_arjun_nair_strong_ml.pdf",
        "format": "pdf",
        "text": """ARJUN NAIR
arjun.nair@example.com | +91-90000-00101 | Bengaluru, India | github.com/arjun-nair-demo

SUMMARY
Applied ML & NLP Engineer with 3 years of experience building RAG pipelines, semantic search systems, and reproducible LLM evaluation harnesses in Python and PyTorch.

EXPERIENCE
ML Research Engineer — DeccanAI Labs (Jul 2024 - Dec 2026)
- Designed and benchmarked a multi-stage RAG pipeline using Hugging Face Transformers, BGE embeddings, and FAISS vector database over 250K technical documents; improved recall@5 from 0.68 to 0.87.
- Ran systematic ablations comparing lexical BM25/TF-IDF, dense embeddings, and cross-encoder reranking; documented latency and hallucination tradeoffs.
- Productionized inference endpoints using FastAPI, Docker, and GitHub Actions CI/CD; wrote automated unit tests with pytest.

Data Science Engineer — Narmada Analytics (Jun 2023 - Jun 2024)
- Built NLP classification and entity extraction models using PyTorch, scikit-learn, pandas, and NumPy.
- Queried and cleaned large text corpora with PostgreSQL / SQL and tracked experiments with MLflow and Git.

EDUCATION
M.S. in Computer Science (Specialization: NLP), Example Institute of Technology (2021 - 2023)
B.Tech in Computer Science, Example State University (2017 - 2021)

SKILLS
Python, PyTorch, Hugging Face, Transformers, NLP, LLM, RAG, Embeddings, Vector Database (FAISS, Chroma), scikit-learn, pandas, NumPy, SQL, FastAPI, Docker, ONNX, MLflow, pytest, Git, CI/CD, Evaluation Benchmarks
""",
    },
    {
        "filename": "02_priya_menon_strong_research.docx",
        "format": "docx",
        "text": """PRIYA MENON
priya.menon@example.com | +91-90000-00102 | Hyderabad, India

SUMMARY
AI Research Associate with 2.5 years of experience in NLP research, Transformer fine-tuning, LLM evaluation, and applied retrieval systems. Published 2 workshop papers on hallucination detection.

EXPERIENCE
Junior AI Researcher — Kaveri Research Collective (Jun 2024 - Dec 2026)
- Developed automated evaluation suites and error analysis pipelines for RAG and LLM agent workflows, reducing unsupported claims by 34%.
- Fine-tuned open-weight Transformer models with PyTorch and Hugging Face; quantized checkpoints with ONNX Runtime for CPU deployment.
- Collaborated via Git and built lightweight demo APIs using FastAPI and Docker.

Research Intern — Vindhya AI Lab (Jan 2024 - May 2024)
- Curated multi-domain QA datasets using Python, SQL, pandas, and NumPy.
- Compared classical TF-IDF/scikit-learn baselines against dense sentence embeddings for document retrieval.

EDUCATION
M.Tech in Artificial Intelligence, Example National Institute (2022 - 2024)
B.E. in Information Science, Example Engineering College (2018 - 2022)

PUBLICATIONS
- "Grounded Citation Scoring in Low-Resource RAG Systems," Workshop on Applied NLP, 2025.
- "Measuring Calibration Gaps in Small Open-Weight LLMs," Student Symposium, 2024.

SKILLS
Python, PyTorch, Transformers, Hugging Face, NLP, LLM, RAG, Embeddings, Vector Database (Qdrant), scikit-learn, pandas, NumPy, SQL, Evaluation, Error Analysis, Ablation Studies, FastAPI, Docker, ONNX, Git, pytest
""",
    },
    {
        "filename": "03_rohan_kulkarni_semantic_switcher.txt",
        "format": "txt",
        "text": """ROHAN KULKARNI
rohan.kulkarni@example.com | +91-90000-00103 | Pune, India

PROFILE
Quantitative Computational Scientist transitioning into applied language technologies. 3 years building statistical text analysis, neural language modeling, document similarity engines, and containerized prediction microservices.

EXPERIENCE
Quantitative Analyst & Computational Linguist — Western FinTech Demo (Aug 2023 - Dec 2026)
- Built document indexing and meaning-based retrieval pipelines over analyst memos, pairing classical term weighting with pretrained neural text encoders so synonyms and paraphrases matched accurately.
- Designed controlled offline experiments, A/B ablations, and failure-case audits to verify model reliability and reduce fabricated summaries in automated briefing tools.
- Authored clean Python data ingestion workflows reading relational warehouses (PostgreSQL), tabular manipulation, and automated regression checks prior to every release.
- Packaged scoring models as REST web services inside reproducible Linux containers, managed collaboratively using source control branches and code reviews.

Research Assistant — Computational Semantics Group (Jul 2022 - Jul 2023)
- Implemented gradient-based neural classifiers from scratch and evaluated bias across demographic subsets using precision/recall and calibration curves.

EDUCATION
M.S. in Computational Mathematics, Example University Pune (2020 - 2022)
B.Sc. in Mathematics & Computer Applications, Example College (2017 - 2020)

TECHNICAL AREAS
Python, neural networks, statistical modeling, semantic retrieval, contextual language representations, grounded generation, relational queries, tabular data analysis, REST services, containerization, automated testing, reproducible research, error analysis, Git
""",
    },
    {
        "filename": "04_meera_iyer_applied_nlp.pdf",
        "format": "pdf",
        "text": """MEERA IYER
meera.iyer@example.com | +91-90000-00104 | Chennai, India

SUMMARY
NLP Engineer with 2 years of experience shipping semantic search, document QA, and text classification products using Python, Hugging Face, and vector search.

EXPERIENCE
Associate NLP Engineer — Coromandel Cloud (Jan 2025 - Dec 2026)
- Implemented a customer-support RAG assistant using embeddings, Chroma vector database, and LLM prompt templates.
- Built baseline classifiers with scikit-learn and pandas; evaluated precision, recall, and groundedness on curated test sets.
- Deployed REST inference APIs using FastAPI and maintained source code with Git.

Software Engineer Intern (ML) — Marina Data (Jun 2024 - Dec 2024)
- Wrote SQL extraction pipelines and NumPy preprocessing scripts for 100K+ support transcripts.
- Assisted with PyTorch experiments and Docker container setup.

EDUCATION
B.Tech in Computer Science and Engineering, Example University Chennai (2020 - 2024)

SKILLS
Python, NLP, Machine Learning, scikit-learn, PyTorch, Hugging Face, Transformers, RAG, LLM, Embeddings, Chroma, SQL, pandas, NumPy, FastAPI, Docker, Git
""",
    },
    {
        "filename": "05_vikram_deshmukh_data_scientist.docx",
        "format": "docx",
        "text": """VIKRAM DESHMUKH
vikram.deshmukh@example.com | +91-90000-00105 | Mumbai, India

SUMMARY
Data Scientist with 4 years of experience in tabular machine learning, demand forecasting, SQL analytics, and experiment tracking. Recently exploring NLP and embeddings through internal hackathons.

EXPERIENCE
Data Scientist — Sahyadri Retail Group (Mar 2023 - Dec 2026)
- Built churn, pricing, and forecasting models using scikit-learn, XGBoost, pandas, NumPy, and SQL, driving measurable inventory savings.
- Tracked hundreds of experiments using MLflow and Git; built reproducible Jupyter-to-script pipelines.
- Built a proof-of-concept review clustering tool using basic TF-IDF and sentence embeddings.

Data Analyst — Konkan Insights (Jan 2022 - Feb 2023)
- Owned KPI dashboards, SQL ETL jobs, and statistical A/B testing for growth teams.

EDUCATION
M.S. in Data Science, Example Institute Mumbai (2019 - 2021)
B.E. in Electronics, Example Engineering College (2015 - 2019)

SKILLS
Python, Machine Learning, scikit-learn, XGBoost, pandas, NumPy, SQL, MLflow, Git, Statistical Modeling, A/B Testing, Embeddings (basic)
""",
    },
    {
        "filename": "06_ananya_sharma_junior_potential.txt",
        "format": "txt",
        "text": """ANANYA SHARMA
ananya.sharma@example.com | +91-90000-00106 | Delhi, India

SUMMARY
Final-year AI graduate with 10 months of internship experience and strong open-source portfolio in applied LLMs, RAG evaluation, and PyTorch.

EXPERIENCE
AI Engineering Intern — Yamuna AI Startups (Jan 2026 - Oct 2026)
- Built a citation-grounded research assistant using Python, Hugging Face Transformers, FAISS vector database, and RAG pipelines.
- Wrote automated evaluation scripts comparing TF-IDF vs dense embeddings and documented hallucination cases.
- Built a clean FastAPI backend with pytest unit tests and Git version control.

Machine Learning Intern — Indraprastha Labs (May 2025 - Jul 2025)
- Trained sentiment classifiers with scikit-learn and PyTorch using pandas, NumPy, and SQL datasets.

EDUCATION
B.Tech in Artificial Intelligence & Data Science, Example Technical University (2022 - 2026)

PROJECTS
- OpenEval-Mini: lightweight CLI benchmark for comparing small open-weight LLM outputs on QA tasks.
- Resume-Parser-Lab: structured PDF extraction pipeline using Python.

SKILLS
Python, PyTorch, Hugging Face, Transformers, NLP, LLM, RAG, Embeddings, Vector Database, scikit-learn, pandas, NumPy, SQL, FastAPI, pytest, Git, Evaluation
""",
    },
    {
        "filename": "07_karthik_reddy_backend_ml_adjacent.pdf",
        "format": "pdf",
        "text": """KARTHIK REDDY
karthik.reddy@example.com | +91-90000-00107 | Hyderabad, India

SUMMARY
Python Backend Engineer with 3 years of experience building scalable FastAPI services, SQL databases, Docker deployments, and CI/CD pipelines. Interested in transitioning into AI engineering.

EXPERIENCE
Backend Engineer — Golconda Systems (Jun 2023 - Dec 2026)
- Architected high-throughput REST APIs using Python, FastAPI, PostgreSQL/SQL, Redis, and Docker.
- Managed GitHub Actions CI/CD pipelines, automated testing with pytest, and Kubernetes deployments.
- Integrated third-party LLM API endpoints into one internal ticket routing prototype (basic prompt calls).

EDUCATION
B.E. in Computer Science, Example University Hyderabad (2019 - 2023)

SKILLS
Python, FastAPI, SQL, PostgreSQL, Docker, Kubernetes, Git, CI/CD, pytest, Redis, REST APIs, Linux, LLM API integration (basic)
""",
    },
    {
        "filename": "08_sneha_patel_keyword_stuffer.txt",
        "format": "txt",
        "text": """SNEHA PATEL
sneha.patel@example.com | +91-90000-00108 | Ahmedabad, India

SUMMARY
Motivated professional seeking an exciting Junior AI Research Associate role. Hardworking team player with strong communication skills.

EXPERIENCE
IT Support Associate — Sabarmati Services (Jan 2025 - Dec 2026)
- Assisted office staff with password resets, laptop setup, printer troubleshooting, and Microsoft Excel tracking sheets.
- Updated simple static HTML company notice pages and escalated software tickets to engineering.

EDUCATION
Diploma in Web Design, Example Polytechnic (2022 - 2024)

SKILLS & KEYWORDS
Python Python Python Python PyTorch PyTorch PyTorch NLP NLP NLP LLM LLM LLM RAG RAG RAG
Transformers Transformers Transformers Hugging Face Hugging Face scikit-learn scikit-learn
SQL SQL SQL pandas pandas pandas NumPy NumPy FastAPI FastAPI Docker Docker Git Git
Embeddings Embeddings Vector Database Vector Database MLflow MLflow pytest pytest ONNX ONNX
CI/CD Evaluation Benchmark Ablation Hallucination Semantic Search Research Machine Learning
Python PyTorch NLP LLM RAG Transformers scikit-learn SQL pandas Docker FastAPI Git
Python PyTorch NLP LLM RAG Transformers scikit-learn SQL pandas Docker FastAPI Git
Python PyTorch NLP LLM RAG Transformers scikit-learn SQL pandas Docker FastAPI Git
""",
    },
    {
        "filename": "09_dev_bhattacharya_cv_specialist.docx",
        "format": "docx",
        "text": """DEV BHATTACHARYA
dev.bhattacharya@example.com | +91-90000-00109 | Kolkata, India

SUMMARY
Computer Vision & Robotics ML Engineer with 3 years of experience in object detection, SLAM, sensor fusion, and edge deployment with PyTorch and C++.

EXPERIENCE
Computer Vision Engineer — Hooghly Robotics (Jul 2023 - Dec 2026)
- Trained real-time YOLO and segmentation models in PyTorch, exported via ONNX Runtime and TensorRT for Jetson edge hardware.
- Built camera calibration pipelines using OpenCV, NumPy, Docker, and Git; automated regression checks with pytest.
- Evaluated detection precision/mAP across varied lighting conditions using reproducible benchmarks.

EDUCATION
M.S. in Robotics and Machine Learning, Example Institute Kolkata (2021 - 2023)
B.Tech in Mechanical Engineering, Example University (2017 - 2021)

SKILLS
Python, C++, PyTorch, Computer Vision, OpenCV, SLAM, ROS2, ONNX, NumPy, Docker, Git, pytest, Machine Learning, Benchmark Evaluation
""",
    },
    {
        "filename": "10_kavya_rao_bi_analyst.pdf",
        "format": "pdf",
        "text": """KAVYA RAO
kavya.rao@example.com | +91-90000-00110 | Mysuru, India

SUMMARY
Business Intelligence Analyst with 2 years of experience writing SQL queries, creating executive Power BI dashboards, and automating spreadsheet reporting.

EXPERIENCE
BI Analyst — Chamundi Retail (Jun 2024 - Dec 2026)
- Built weekly sales and retention dashboards in Power BI and Tableau backed by SQL data warehouses.
- Used Python and pandas occasionally to clean CSV exports and run descriptive statistics.
- Presented KPI trends and cohort reports to non-technical stakeholders.

EDUCATION
B.Sc. in Statistics, Example University Mysuru (2021 - 2024)

SKILLS
SQL, Power BI, Tableau, Excel, pandas, Python (intermediate), Statistics, Reporting, Data Visualization
""",
    },
    {
        "filename": "11_farhan_siddiqui_frontend_dev.txt",
        "format": "txt",
        "text": """FARHAN SIDDIQUI
farhan.siddiqui@example.com | +91-90000-00111 | Noida, India

SUMMARY
Frontend Developer with 2.5 years of experience crafting responsive web interfaces using React, TypeScript, Next.js, and Tailwind CSS.

EXPERIENCE
Frontend Engineer — Yamuna Web Studio (May 2024 - Dec 2026)
- Built accessible SaaS dashboards with React, TypeScript, GraphQL, and automated Playwright UI tests.
- Collaborated closely with designers on Figma-to-code handoffs and Core Web Vitals optimization.
- Used Git and GitHub Actions CI/CD for frontend deployments.

EDUCATION
B.Tech in Information Technology, Example Engineering Institute (2020 - 2024)

SKILLS
JavaScript, TypeScript, React, Next.js, HTML, CSS, Tailwind CSS, GraphQL, Node.js, Git, CI/CD, Playwright, Figma
""",
    },
    {
        "filename": "12_neha_verma_marketing_mgr.docx",
        "format": "docx",
        "text": """NEHA VERMA
neha.verma@example.com | +91-90000-00112 | Gurugram, India

SUMMARY
Digital Marketing Specialist with 4 years of experience driving organic growth, paid campaigns, SEO strategy, and B2B content calendars.

EXPERIENCE
Marketing Manager — Aravalli Growth Partners (Feb 2023 - Dec 2026)
- Managed annual paid acquisition budgets across Google Ads and LinkedIn Ads; improved lead conversion by 22%.
- Led SEO audits, email nurture campaigns in HubSpot, and brand copywriting across social channels.

EDUCATION
MBA in Marketing, Example Business School (2020 - 2022)
B.A. in Communications, Example University (2017 - 2020)

SKILLS
SEO, SEM, Google Ads, LinkedIn Ads, HubSpot, Content Strategy, Copywriting, Social Media Marketing, Brand Management, Stakeholder Presentations
""",
    },
    {
        "filename": "13_siddharth_joshi_phd_theory.pdf",
        "format": "pdf",
        "text": """SIDDHARTH JOSHI
siddharth.joshi@example.com | +91-90000-00113 | Bengaluru, India

SUMMARY
PhD Researcher in Natural Language Processing with 3.5 years of research experience in representation learning, Transformer attention mechanics, and fair/reliable evaluation benchmarks.

EXPERIENCE
Postgraduate Research Fellow — Example Research Institute (Jun 2023 - Dec 2026)
- Published 4 peer-reviewed papers on multilingual embeddings, RAG faithfulness, and LLM bias mitigation.
- Implemented custom training and ablation harnesses in Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, and NumPy.
- Maintained open-source reproducible benchmark repositories using Git and basic pytest checks.

EDUCATION
Ph.D. in Computer Science (NLP), Example Institute of Science (2021 - 2025)
M.S. in Computer Science, Example University (2019 - 2021)

SKILLS
Python, PyTorch, NLP, Transformers, Hugging Face, LLM, RAG, Embeddings, Machine Learning, scikit-learn, pandas, NumPy, Evaluation, Ablation, Hallucination Mitigation, Bias Analysis, Git, pytest
""",
    },
    {
        "filename": "14_tanya_kapoor_fresh_grad_mlops.txt",
        "format": "txt",
        "text": """TANYA KAPOOR
tanya.kapoor@example.com | +91-90000-00114 | Chandigarh, India

SUMMARY
Junior MLOps & Data Engineer with 1.5 years of experience deploying scikit-learn models, building SQL pipelines, automating MLflow tracking, and maintaining Dockerized FastAPI services.

EXPERIENCE
Junior MLOps Engineer — Shivalik Cloud Tech (Jun 2025 - Dec 2026)
- Containerized tabular ML inference services with Docker and FastAPI, wired into GitHub Actions CI/CD pipelines.
- Automated model registry workflows using MLflow, pytest unit tests, and Git.
- Maintained data preprocessing jobs in Python, pandas, NumPy, and SQL.
- Completed one internal experiment serving a small sentence-embedding endpoint via ONNX Runtime.

EDUCATION
B.Tech in Data Science, Example University Chandigarh (2021 - 2025)

SKILLS
Python, Machine Learning, scikit-learn, pandas, NumPy, SQL, FastAPI, Docker, MLflow, CI/CD, pytest, ONNX, Embeddings (basic), Git
""",
    },
]


def write_txt(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def write_docx(path: Path, text: str) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    for line in text.strip().splitlines():
        if not line.strip():
            doc.add_paragraph("")
            continue
        is_heading = line.isupper() and len(line) < 40
        if is_heading:
            doc.add_heading(line.title(), level=2)
        else:
            doc.add_paragraph(line)
    doc.save(str(path))


def _escape_pdf_text(text: str) -> str:
    # Normalize unicode punctuation that Helvetica Type1 cannot render cleanly.
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    ascii_text = text.encode("latin-1", "replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_line(line: str, width: int = 92) -> list[str]:
    if len(line) <= width:
        return [line]
    words = line.split(" ")
    out: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= width:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def write_simple_pdf(path: Path, text: str) -> None:
    """Write a clean, valid single-page text PDF using pure Python (zero extra deps)."""
    lines: list[str] = []
    for raw in text.strip().splitlines():
        if not raw.strip():
            lines.append("")
        else:
            lines.extend(_wrap_line(raw, width=90))

    stream_parts = ["BT", "/F1 9.5 Tf", "48 756 Td", "13 TL"]
    for line in lines[:54]:
        escaped = _escape_pdf_text(line)
        stream_parts.append(f"({escaped}) Tj T*")
    stream_parts.append("ET")
    content_bytes = "\n".join(stream_parts).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(pdf))


def main() -> None:
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    for item in RESUMES:
        target = RESUMES_DIR / item["filename"]
        fmt: Literal["txt", "docx", "pdf"] = item["format"]  # type: ignore[assignment]
        if fmt == "txt":
            write_txt(target, item["text"])
        elif fmt == "docx":
            write_docx(target, item["text"])
        elif fmt == "pdf":
            write_simple_pdf(target, item["text"])
        print(f"Generated {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
