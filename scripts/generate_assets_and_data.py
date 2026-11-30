"""Generate banner asset, synthetic multi-domain Resume.csv dataset, and sample PDF/TXT resumes."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "sample_resumes"


def create_banner(output_path: Path) -> None:
    """Render a crisp dark-slate & cyan hero banner image for the Streamlit app."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1400, 320
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Subtle gradient & geometric accent bars.
    for x in range(width):
        ratio = x / width
        r = int(15 + 10 * ratio)
        g = int(23 + 28 * ratio)
        b = int(42 + 45 * ratio)
        draw.line([(x, 0), (x, height)], fill=(r, g, b))

    draw.rectangle([(0, 0), (14, height)], fill=(56, 189, 248))
    draw.ellipse([(1060, -60), (1440, 320)], outline=(56, 189, 248), width=3)
    draw.ellipse([(1130, 10), (1390, 270)], outline=(14, 165, 233), width=2)

    try:
        title_font = ImageFont.truetype("arialbd.ttf", 52)
        sub_font = ImageFont.truetype("arial.ttf", 24)
        tag_font = ImageFont.truetype("arialbd.ttf", 18)
    except OSError:
        title_font = ImageFont.load_default()
        sub_font = ImageFont.load_default()
        tag_font = ImageFont.load_default()

    draw.text((64, 58), "FUTURE INTERNSHIP · ML TASK 3 (2026)", fill=(56, 189, 248), font=tag_font)
    draw.text((64, 104), "AI Resume & Candidate Screening System", fill=(248, 250, 252), font=title_font)
    draw.text(
        (64, 182),
        "NLP Skill Extraction  |  Semantic & TF-IDF Matching  |  Weighted Ranking & Skill Gap Insights",
        fill=(203, 213, 225),
        font=sub_font,
    )
    draw.rounded_rectangle([(64, 240), (355, 282)], radius=8, fill=(14, 165, 233))
    draw.text((84, 251), "Explainable Recruiter Decision Support", fill=(15, 23, 42), font=tag_font)
    img.save(output_path)


CATEGORY_TEMPLATES = {
    "Machine Learning": {
        "titles": ["Machine Learning Engineer", "Applied AI Engineer", "NLP Engineer", "ML Research Associate"],
        "core": ["python", "machine learning", "scikit-learn", "pytorch", "tensorflow", "nlp", "bert", "transformers"],
        "secondary": ["pandas", "numpy", "spacy", "nltk", "docker", "fastapi", "sql", "feature engineering", "model evaluation", "hugging face", "langchain", "rag"],
        "projects": [
            "Built an end-to-end semantic search and document ranking pipeline using BERT embeddings and FastAPI.",
            "Trained gradient-boosted and neural classifiers with cross-validation, improving macro F1-score by 14%.",
            "Deployed containerized inference microservices on AWS using Docker and automated CI/CD checks.",
        ],
    },
    "Data Science": {
        "titles": ["Data Scientist", "Quantitative Analyst", "Decision Scientist", "Product Data Scientist"],
        "core": ["python", "sql", "pandas", "numpy", "scikit-learn", "statistics", "predictive modeling"],
        "secondary": ["a/b testing", "exploratory data analysis", "xgboost", "lightgbm", "matplotlib", "seaborn", "power bi", "tableau", "bigquery"],
        "projects": [
            "Designed customer churn propensity models and A/B experiments driving a 9% retention lift.",
            "Performed exploratory data analysis and statistical hypothesis testing across 4M+ transactional records.",
            "Built forecasting pipelines and interactive executive scorecards in Power BI and Python.",
        ],
    },
    "Test & QA Engineering": {
        "titles": ["Test & Automation Engineer", "QA Automation Engineer", "Hardware Validation Engineer", "SDET"],
        "core": ["testing", "automation", "python", "debugging", "troubleshooting", "system validation"],
        "secondary": ["pytest", "selenium", "playwright", "electronics", "circuit design", "sql", "mysql", "linux", "git", "jenkins", "ci/cd", "tcp/ip", "wireshark"],
        "projects": [
            "Automated PCB and embedded hardware validation suites in Python and pytest, reducing test cycle time by 45%.",
            "Performed root-cause debugging, circuit troubleshooting, and regression testing across Linux test benches.",
            "Developed SQL verification scripts and automated CI/CD regression pipelines using Jenkins.",
        ],
    },
    "Software Engineering": {
        "titles": ["Backend Software Engineer", "Full Stack Developer", "Software Engineer", "API Platform Engineer"],
        "core": ["python", "java", "javascript", "rest api", "postgresql", "git", "unit testing"],
        "secondary": ["fastapi", "django", "flask", "react", "node.js", "docker", "redis", "microservices", "c++", "typescript", "linux", "ci/cd"],
        "projects": [
            "Architected high-throughput REST APIs and microservices in FastAPI backed by PostgreSQL and Redis.",
            "Implemented modular backend services with 90%+ unit test coverage and automated GitHub Actions workflows.",
            "Refactored legacy data access layers, cutting p95 API latency from 420ms to 110ms.",
        ],
    },
    "Data Analytics": {
        "titles": ["Data Analyst", "Business Intelligence Analyst", "Reporting Analyst", "Analytics Specialist"],
        "core": ["sql", "excel", "power bi", "tableau", "data analysis", "data visualization"],
        "secondary": ["python", "pandas", "mysql", "postgresql", "etl", "statistics", "a/b testing", "matplotlib", "plotly"],
        "projects": [
            "Developed automated SQL ETL queries and Power BI dashboards tracking KPIs across 12 regional teams.",
            "Cleaned and reconciled multi-source sales and operations tables using Python, Pandas, and Excel.",
            "Partnered with product stakeholders to define funnel metrics and cohort retention reports.",
        ],
    },
    "DevOps & Cloud": {
        "titles": ["DevOps Engineer", "Cloud Infrastructure Engineer", "Site Reliability Engineer", "Platform Engineer"],
        "core": ["docker", "kubernetes", "aws", "linux", "ci/cd", "terraform"],
        "secondary": ["python", "bash", "github actions", "jenkins", "azure", "gcp", "git", "networking", "tcp/ip", "microservices"],
        "projects": [
            "Provisioned multi-environment AWS infrastructure using Terraform, Docker, and Kubernetes.",
            "Built zero-downtime GitHub Actions and Jenkins CI/CD pipelines with automated security scanning.",
            "Managed Linux server fleets, container observability, and incident response automation.",
        ],
    },
    "Cybersecurity": {
        "titles": ["Cybersecurity Analyst", "Network Security Engineer", "Security Operations Specialist", "SOC Analyst"],
        "core": ["networking", "tcp/ip", "wireshark", "linux", "troubleshooting"],
        "secondary": ["python", "bash", "routing", "switching", "unix", "aws", "azure", "debugging", "automation"],
        "projects": [
            "Investigated network anomalies via Wireshark packet inspection and TCP/IP traffic analysis.",
            "Automated log triage and vulnerability alerting scripts in Python and Bash across Linux hosts.",
            "Hardened firewall routing/switching rules and conducted regular system security validation.",
        ],
    },
    "HR & Operations": {
        "titles": ["Technical Recruiter", "Talent Acquisition Specialist", "HR Operations Analyst", "People Operations Partner"],
        "core": ["communication", "stakeholder management", "project management", "leadership"],
        "secondary": ["excel", "agile", "scrum", "problem solving", "data analysis", "power bi", "sql"],
        "projects": [
            "Managed full-cycle technical hiring pipelines for engineering and data teams across 40+ roles.",
            "Built hiring funnel tracking spreadsheets in Excel and Power BI to reduce time-to-hire by 22%.",
            "Coordinated structured interview rubrics and cross-functional stakeholder alignment.",
        ],
    },
}

DEGREES = [
    "B.Tech in Computer Science",
    "B.E. in Electronics & Communication",
    "M.Tech in Artificial Intelligence",
    "M.Sc. in Data Science",
    "B.Sc. in Information Technology",
    "Bachelor of Engineering",
]


def generate_resume_csv(output_path: Path, samples_per_category: int = 12) -> pd.DataFrame:
    """Generate a clean, realistic multi-category Resume.csv dataset."""
    rng = random.Random(42)
    rows = []
    idx = 1001

    for category, cfg in CATEGORY_TEMPLATES.items():
        for i in range(samples_per_category):
            title = cfg["titles"][i % len(cfg["titles"])]
            years = round(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7]), 1)
            degree = DEGREES[(idx + i) % len(DEGREES)]
            core_sample = rng.sample(cfg["core"], k=min(len(cfg["core"]), rng.randint(4, len(cfg["core"]))))
            sec_sample = rng.sample(cfg["secondary"], k=min(len(cfg["secondary"]), rng.randint(4, 7)))
            # Add occasional cross-domain skills for realistic overlap.
            all_skills = list(dict.fromkeys(core_sample + sec_sample))
            projects = rng.sample(cfg["projects"], k=2)

            resume_text = (
                f"Candidate ID {idx} | {title}\n"
                f"Summary: Results-driven {title} with {years}+ years of experience delivering reliable solutions. "
                f"Education: {degree}.\n"
                f"Technical Skills: {', '.join(all_skills)}.\n"
                f"Experience:\n"
                f"- {projects[0]}\n"
                f"- {projects[1]}\n"
                f"- Collaborated in agile teams with strong problem solving and communication."
            )
            rows.append({
                "ID": idx,
                "Category": category,
                "Resume_str": resume_text,
            })
            idx += 1

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


SAMPLE_CANDIDATES = [
    (
        "Aarav_Sharma_Test_Automation.pdf",
        [
            "AARAV SHARMA",
            "aarav.sharma@example.com | Bengaluru, India | Test & Automation Engineer",
            "",
            "SUMMARY",
            "Test & Automation Engineer with 3.5+ years of experience in electronics testing,",
            "hardware troubleshooting, circuit design verification, and automated system validation.",
            "",
            "TECHNICAL SKILLS",
            "Python, pytest, SQL, MySQL, Electronics, Circuit Design, System Validation,",
            "Debugging, Troubleshooting, Automation, Linux, Git, Docker, CI/CD, Jenkins, TCP/IP, Wireshark",
            "",
            "EXPERIENCE",
            "Senior Test Engineer | VoltEdge Electronics (2022 - Present)",
            "- Automated end-to-end electronics testing and system validation workflows using Python and pytest.",
            "- Built SQL (MySQL) validation scripts to audit telemetry logs across 50+ test benches.",
            "- Performed root-cause debugging, circuit troubleshooting, and TCP/IP packet inspection with Wireshark.",
            "- Integrated automated regression suites into Jenkins CI/CD pipelines on Linux.",
            "",
            "EDUCATION",
            "B.E. in Electronics and Communication Engineering",
        ],
    ),
    (
        "Priya_Nair_ML_Engineer.pdf",
        [
            "PRIYA NAIR",
            "priya.nair@example.com | Hyderabad, India | Machine Learning Engineer",
            "",
            "SUMMARY",
            "Machine Learning Engineer with 3 years of experience building NLP, BERT, and",
            "predictive analytics pipelines in Python and deploying scalable FastAPI services.",
            "",
            "TECHNICAL SKILLS",
            "Python, Machine Learning, Deep Learning, NLP, BERT, Transformers, Scikit-learn,",
            "PyTorch, TensorFlow, spaCy, NLTK, Pandas, NumPy, SQL, PostgreSQL, FastAPI, Docker, AWS, Git",
            "",
            "EXPERIENCE",
            "ML Engineer | TalentPulse AI (2023 - Present)",
            "- Built a semantic candidate ranking engine using BERT (transformers), spaCy, and Scikit-learn.",
            "- Engineered NLP preprocessing pipelines, feature engineering, and cross-validated model evaluation.",
            "- Deployed containerized FastAPI prediction microservices on AWS with Docker and CI/CD.",
            "",
            "EDUCATION",
            "M.Tech in Artificial Intelligence & Data Science",
        ],
    ),
    (
        "Rohan_Verma_Data_Scientist.pdf",
        [
            "ROHAN VERMA",
            "rohan.verma@example.com | Pune, India | Data Scientist",
            "",
            "SUMMARY",
            "Data Scientist with 2.5 years of experience in statistical modeling, A/B testing,",
            "exploratory data analysis, and business intelligence dashboards.",
            "",
            "TECHNICAL SKILLS",
            "Python, SQL, Pandas, NumPy, Scikit-learn, XGBoost, Statistics, A/B Testing,",
            "Exploratory Data Analysis, Predictive Modeling, Matplotlib, Seaborn, Power BI, Tableau, Excel",
            "",
            "EXPERIENCE",
            "Data Scientist | RetailMetric Analytics (2023 - Present)",
            "- Built customer churn and demand forecasting models using Scikit-learn and XGBoost.",
            "- Executed A/B testing and statistical inference on 2M+ customer sessions using Python and SQL.",
            "- Delivered executive Power BI and Tableau dashboards for stakeholder decision making.",
            "",
            "EDUCATION",
            "M.Sc. in Data Science",
        ],
    ),
    (
        "Sneha_Kulkarni_QA_Analyst.pdf",
        [
            "SNEHA KULKARNI",
            "sneha.kulkarni@example.com | Chennai, India | QA & Software Test Engineer",
            "",
            "SUMMARY",
            "QA Engineer with 2 years of experience in automated web testing, SQL validation,",
            "and defect debugging across agile product teams.",
            "",
            "TECHNICAL SKILLS",
            "Python, Testing, Automation, Selenium, Playwright, pytest, SQL, MySQL,",
            "Git, Linux, Debugging, Agile, Scrum",
            "",
            "EXPERIENCE",
            "QA Automation Engineer | CloudCart Systems (2024 - Present)",
            "- Automated UI and API regression test suites using Python, Selenium, and pytest.",
            "- Executed backend SQL queries in MySQL to validate order and billing integrity.",
            "- Collaborated with developers to triage bugs and verify system releases.",
            "",
            "EDUCATION",
            "B.Tech in Computer Science",
        ],
    ),
    (
        "Vikram_Patel_Backend_Dev.pdf",
        [
            "VIKRAM PATEL",
            "vikram.patel@example.com | Bengaluru, India | Backend Software Engineer",
            "",
            "SUMMARY",
            "Backend Software Engineer with 4 years of experience architecting Python and Java",
            "microservices, REST APIs, and distributed database systems.",
            "",
            "TECHNICAL SKILLS",
            "Python, Java, C++, FastAPI, Django, PostgreSQL, Redis, REST API, Microservices,",
            "Docker, Kubernetes, AWS, Linux, Git, Unit Testing, CI/CD, Kafka",
            "",
            "EXPERIENCE",
            "Software Engineer II | FinFlow Technologies (2022 - Present)",
            "- Designed fault-tolerant REST APIs and microservices with FastAPI, PostgreSQL, and Redis.",
            "- Containerized services with Docker and deployed on AWS Kubernetes clusters via CI/CD.",
            "- Maintained high unit testing coverage with pytest and automated code quality gates.",
            "",
            "EDUCATION",
            "B.Tech in Information Technology",
        ],
    ),
    (
        "Ananya_Iyer_Junior_Analyst.pdf",
        [
            "ANANYA IYER",
            "ananya.iyer@example.com | Mumbai, India | Junior Data Analyst",
            "",
            "SUMMARY",
            "Entry-level Data Analyst with 1 year of experience in SQL reporting, Excel modeling,",
            "and interactive visualization.",
            "",
            "TECHNICAL SKILLS",
            "SQL, Excel, Power BI, Python, Pandas, Data Analysis, Data Visualization, Statistics",
            "",
            "EXPERIENCE",
            "Junior Data Analyst | MetroRetail Insights (2025 - Present)",
            "- Built weekly KPI trackers in Excel and Power BI using SQL queries against MySQL.",
            "- Automated data cleaning scripts in Python and Pandas, saving 6 hours per week.",
            "",
            "EDUCATION",
            "B.Sc. in Statistics",
        ],
    ),
]


def write_pdf_resume(path: Path, lines: list[str]) -> None:
    """Create a clean, readable single-page PDF resume using reportlab."""
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    y = height - 56

    for idx, line in enumerate(lines):
        if idx == 0:
            c.setFont("Helvetica-Bold", 16)
        elif line.isupper() and len(line) > 2:
            c.setFont("Helvetica-Bold", 11)
        else:
            c.setFont("Helvetica", 10)
        c.drawString(54, y, line)
        y -= 18 if idx == 0 else 15
        if y < 50:
            c.showPage()
            y = height - 56

    c.save()


def create_sample_resumes(samples_dir: Path) -> None:
    """Write sample PDF and TXT resumes for immediate out-of-the-box screening."""
    for filename, lines in SAMPLE_CANDIDATES:
        write_pdf_resume(samples_dir / filename, lines)

    txt_resume = (
        "KARTHIK RAO\n"
        "karthik.rao@example.com | DevOps & Embedded Systems Engineer\n\n"
        "Summary: 3 years of experience in Linux systems, automation, electronics validation, and networking.\n"
        "Skills: Python, C, C++, Linux, Unix, Docker, Automation, Testing, Electronics, "
        "Troubleshooting, Debugging, TCP/IP, Routing, Switching, Git\n"
        "Education: B.E. in Electronics Engineering\n"
    )
    (samples_dir / "Karthik_Rao_Systems_Embedded.txt").write_text(txt_resume, encoding="utf-8")


def main() -> None:
    create_banner(ASSETS_DIR / "banner.png")
    df = generate_resume_csv(DATA_DIR / "Resume.csv", samples_per_category=12)
    create_sample_resumes(SAMPLES_DIR)
    print(f"Created banner, {len(df)} CSV resumes, and sample PDF/TXT resumes in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()

