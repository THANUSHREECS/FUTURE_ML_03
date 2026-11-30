# 🤖 AI Resume & Candidate Screening System (`FUTURE_ML_03`)

An explainable, full-featured **AI Talent Intelligence & Resume Screening Platform** built for **Future Interns — Machine Learning Task 3 (2026)**.  
It automates unstructured resume ingestion (`PDF`, `DOCX`, `TXT`, and batch `CSV`), extracts structured skills and experience via NLP, evaluates ATS readiness, ranks candidates with weighted hybrid matching, simulates upskilling impact, and generates tailored interview guides for hiring teams.

---

## ✨ Complete Feature Suite

### Core ML & NLP Screening
- **Multi-Format Document Ingestion:** Parses `.pdf` (`pdfplumber` + `PyPDF2` fallback), `.docx` (`python-docx`), `.txt`, pasted text, and batch `Resume.csv` datasets.
- **Technical Token Preservation & Boundary-Safe Skill Extraction:** Preserves `C++`, `C#`, `Node.js`, `TCP/IP`, and `CI/CD` while avoiding substring false positives (e.g., `"c"` never falsely matches `"science"` or `"machine"`), powered by curated taxonomy aliases and `spaCy PhraseMatcher`.
- **Job Description Parsing & Custom Skill Weighting:** Separates **Required (`2.0x`)** vs. **Preferred (`1.0x`)** skills, parses minimum years of experience, and lets recruiters tune weights (`0.5`–`3.0`) per skill.
- **Hybrid Semantic & Lexical Matching:** Automatically uses **BERT (`all-MiniLM-L6-v2`)** embeddings when `sentence-transformers` is installed, or **Scikit-learn TF-IDF (1–2 gram) + TruncatedSVD (LSA)** latent semantic similarity offline.
- **Supervised Role Classification:** Trained `TfidfVectorizer + LogisticRegression` pipeline ([models/resume_classifier.joblib](models/resume_classifier.joblib)) predicting each candidate's primary domain across 8 job categories.

### Advanced Recruiter & HR-Tech Capabilities
- **ATS Readiness & Impact Audit:** Scores every resume (`0–100`) on section completeness, contact/profile links, quantified impact metrics (`40%`, `50+`, `2x`), action verbs, and actionable improvement recommendations.
- **Live "What-If" Skill Simulator:** Toggle missing skills for any candidate to preview how acquiring them improves their weighted score and fit tier.
- **Blind Screening Mode (Bias Reduction):** Anonymizes candidate names (`Anonymous Candidate #01`, `#02`, ...) and redacts emails/URLs in previews for skills-first shortlisting.
- **Role-Aware Interview Question Generator:** Automatically builds tailored technical verification questions (from matched skills), skill-gap ramp-up probes (from missing skills), and seniority scenario questions.
- **Interactive Visual Analytics & Hiring Packet Export:**
  - 5-axis **Multi-Dimensional Radar Chart**, overall score bar chart, and **Skill Coverage Matrix Heatmap** (Plotly).
  - Mandatory-skill **Knockout Filters**, score cutoffs, **Shortlist Decision Tracker**, side-by-side comparison, native PDF preview, and downloadable **CSV**, **JSON**, and **Markdown Hiring Packet** reports.

---

## 🧠 How Resumes Are Scored

$$\text{Final Score} = w_{\text{skill}} \cdot S_{\text{skill}} + w_{\text{sim}} \cdot S_{\text{similarity}} + w_{\text{exp}} \cdot S_{\text{experience}}$$

Default weights (configurable in the sidebar):
- **Weighted Skill Match ($w_{\text{skill}} = 0.50$):** Coverage of JD skill weights (Required `2.0x`, Preferred `1.0x`).
- **Semantic / Text Similarity ($w_{\text{sim}} = 0.35$):** BERT cosine similarity or calibrated TF-IDF + LSA similarity.
- **Experience Fit ($w_{\text{exp}} = 0.15$):** Detected years of experience relative to JD minimum years.

| Overall Score | Fit Tier | Recommended Action |
|---|---|---|
| **≥ 75%** | `Strong Fit` | Shortlist for Technical Interview |
| **50% – 74.9%** | `Moderate Fit` | Consider for Phone Screen |
| **< 50%** | `Low Fit` | Hold / Upskilling Needed |

---

## 📁 Project Structure

```text
FUTURE_ML_03/
├── .streamlit/config.toml              # Modern SaaS theme configuration
├── app.py                              # Interactive Streamlit Recruiter Platform
├── api.py                              # FastAPI REST API (/health, /screen, /audit, /interview-questions)
├── utils.py                            # Backwards-compatible facade over src/
├── requirements.txt                    # Python dependencies
├── assets/banner.png                   # App hero banner
├── src/
│   ├── preprocessor.py                 # PDF/DOCX/TXT extraction & NLP text cleaning
│   ├── skill_extractor.py              # Boundary-safe skill taxonomy, spaCy PhraseMatcher & profile parser
│   ├── jd_parser.py                    # Required vs. preferred JD parser & skill weighting
│   ├── scorer.py                       # Hybrid BERT / TF-IDF+LSA scoring, blind mode & explainability
│   ├── resume_auditor.py               # ATS readiness & quantified impact auditor
│   ├── interview_generator.py          # Tailored technical & skill-gap interview question generator
│   └── classifier.py                   # Supervised TF-IDF + LogisticRegression role classifier
├── data/
│   ├── Resume.csv                      # Multi-category resume dataset (96 resumes, 8 domains)
│   ├── job_descriptions.json           # 5 preset real-world Job Descriptions
│   └── sample_resumes/                 # Ready-to-test sample PDF & TXT candidate resumes
├── models/resume_classifier.joblib     # Trained resume category classifier
├── reports/                            # Evaluation metrics JSON & confusion matrix plots
├── scripts/
│   ├── generate_assets_and_data.py     # Generates banner, Resume.csv, and sample PDF/TXT resumes
│   └── train_evaluate.py               # Trains classifier and runs Precision@5 ranking benchmark
├── notebooks/resume_screening_pipeline.ipynb
└── tests/test_screening_pipeline.py    # Automated pytest suite
```

---

## 🚀 Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# Launch Streamlit Dashboard
streamlit run app.py

# Or launch FastAPI REST Service
uvicorn api:app --reload --port 8000

# Run Automated Tests & Evaluation Benchmark
pytest -v
python scripts/train_evaluate.py
```
