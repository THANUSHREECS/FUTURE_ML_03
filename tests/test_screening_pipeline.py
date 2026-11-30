"""Automated unit and integration tests for the AI Resume Screening System."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api import (
    AuditRequest,
    CandidateInput,
    InterviewRequest,
    ScreenRequest,
    audit_single_resume,
    build_interview_guide,
    health_check,
    screen_resumes,
)
from src.classifier import load_classifier, predict_category
from src.interview_generator import generate_interview_questions
from src.jd_parser import parse_job_description
from src.preprocessor import clean_text, extract_text
from src.resume_auditor import audit_resume
from src.scorer import (
    compute_tfidf_similarity,
    compute_weighted_skill_score,
    screen_candidates,
    skill_gap,
)
from src.skill_extractor import extract_candidate_profile, extract_skills


def test_clean_text_preserves_tech_tokens():
    raw = "Proficient in C++, C#, Node.js, TCP/IP, CI/CD, and Python 3.10. Contact: dev@example.com"
    cleaned = clean_text(raw)
    assert "c++" in cleaned
    assert "tcp/ip" in cleaned
    assert "ci/cd" in cleaned
    assert "node.js" in cleaned
    assert "dev@example.com" not in cleaned


def test_extract_skills_avoids_substring_false_positives():
    text = "Built machine learning models in data science using JavaScript, Python, and C++."
    skills = extract_skills(text)
    assert "python" in skills
    assert "c++" in skills
    assert "javascript" in skills
    assert "machine learning" in skills
    assert "data science" in skills
    assert "c" not in skills
    assert "java" not in skills


def test_extract_skills_recognizes_explicit_c_and_aliases():
    text = "Languages: C, C++, Python. Tools: sklearn, k8s, postgres, powerbi."
    skills = extract_skills(text)
    assert "c" in skills
    assert "c++" in skills
    assert "scikit-learn" in skills
    assert "kubernetes" in skills
    assert "postgresql" in skills
    assert "power bi" in skills


def test_extract_candidate_profile_experience_and_education():
    text = (
        "Senior Engineer with 4.5+ years of experience in Python and SQL.\n"
        "Education: M.Tech in Computer Science.\n"
        "Email: candidate@example.org"
    )
    profile = extract_candidate_profile(text)
    assert profile.years_experience == pytest.approx(4.5)
    assert profile.education_level == "Master's Degree"
    assert profile.email == "candidate@example.org"
    assert "python" in profile.skills
    assert "sql" in profile.skills


def test_jd_parser_separates_required_and_preferred_skills():
    jd_text = (
        "Role: ML Engineer\n"
        "Looking for an ML Engineer with 2+ years of experience.\n"
        "Required Skills:\n"
        "- Python, Scikit-learn, NLP\n"
        "Preferred Skills:\n"
        "- Docker, AWS\n"
    )
    parsed = parse_job_description(jd_text)
    assert parsed.role_title == "ML Engineer"
    assert parsed.min_years_experience == pytest.approx(2.0)
    assert {"python", "scikit-learn", "nlp"}.issubset(set(parsed.required_skills))
    assert {"docker", "aws"}.issubset(set(parsed.preferred_skills))
    assert parsed.skill_weights["python"] == pytest.approx(2.0)
    assert parsed.skill_weights["docker"] == pytest.approx(1.0)


def test_weighted_skill_score_and_gap():
    weights = {"python": 2.0, "sql": 2.0, "docker": 1.0}
    score, matched, missing = compute_weighted_skill_score(["python", "docker"], weights)
    assert score == pytest.approx(60.0)
    assert matched == ["python", "docker"]
    assert missing == ["sql"]
    m2, miss2 = skill_gap(["python"], ["python", "sql"])
    assert m2 == ["python"]
    assert miss2 == ["sql"]


def test_tfidf_and_lsa_similarity_orders_relevant_resume_highest():
    docs = [
        "python machine learning nlp bert scikit learn fastapi docker",
        "sales marketing powerpoint customer outreach cold calling",
        "sql excel power bi dashboard reporting",
        "python scikit learn nlp transformers deep learning pytorch",
    ]
    sims = compute_tfidf_similarity(docs, "python nlp bert scikit learn machine learning")
    assert len(sims) == 4
    assert sims[0] > sims[1]
    assert sims[3] > sims[1]


def test_resume_auditor_scores_structure_and_impacts():
    strong_text = (
        "Summary: Senior ML Engineer\n"
        "Email: lead@example.com | https://github.com/lead\n"
        "Technical Skills: Python, PyTorch, NLP, Docker, SQL\n"
        "Experience:\n"
        "- Architected and deployed NLP pipelines reducing latency by 40% across 50+ microservices.\n"
        "- Automated model evaluation workflows and led a team of 4 engineers to deliver 2x throughput.\n"
        "Education: M.Tech in Computer Science\n"
        + (" delivered reliable production systems" * 12)
    )
    weak_text = "I worked on things."
    strong_audit = audit_resume(strong_text)
    weak_audit = audit_resume(weak_text)
    assert strong_audit.ats_score > weak_audit.ats_score
    assert strong_audit.has_email is True
    assert strong_audit.has_links is True
    assert "40%" in strong_audit.quantified_impacts
    assert len(weak_audit.improvement_tips) >= 3


def test_interview_question_generator_covers_strengths_and_gaps():
    questions = generate_interview_questions(
        role_title="Test & Automation Engineer",
        matched_skills=["python", "pytest"],
        missing_required=["docker"],
        missing_preferred=["wireshark"],
        years_experience=4.0,
    )
    assert len(questions["Technical Verification (Matched Skills)"]) == 2
    assert len(questions["Skill-Gap & Ramp-Up Probes"]) == 2
    assert "4.0+" in questions["Role & Experience Scenario"][0]


def test_screen_candidates_ranks_strong_match_first_and_supports_blind_mode():
    jd = (
        "Role: Test & Automation Engineer\n"
        "We need a Test Engineer with 2+ years of experience.\n"
        "Required Skills: Python, Electronics, Testing, Debugging, SQL.\n"
        "Preferred Skills: Docker, TCP/IP.\n"
    )
    strong_resume = (
        "Aarav Sharma | aarav@example.com\n"
        "Test Automation Engineer with 4 years of experience in electronics testing, "
        "debugging, Python pytest automation, SQL validation, Docker, and TCP/IP. Improved speed by 35%."
    )
    weak_resume = (
        "Jane Doe | jane@example.com\n"
        "HR Operations Partner with 1 year of experience in Excel, communication, and recruitment."
    )
    results, _, engine_used = screen_candidates(
        candidates=[("Weak_HR.txt", weak_resume), ("Strong_Test.txt", strong_resume)],
        job_description=jd,
        engine="tfidf",
        blind_mode=True,
    )
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].original_name == "Strong_Test.txt"
    assert results[0].candidate_name == "Anonymous Candidate #01"
    assert "[EMAIL REDACTED]" in results[0].raw_preview
    assert "aarav@example.com" not in results[0].raw_preview
    assert results[0].final_score > results[1].final_score
    assert results[0].fit_tier == "Strong Fit"
    assert results[0].ats_score > 0
    assert "python" in results[0].matched_skills
    assert "python" in results[1].missing_required_skills
    assert engine_used == "TF-IDF + LSA (Scikit-learn)"


def test_sample_pdf_extraction_and_classifier_if_present():
    sample_pdf = ROOT / "data" / "sample_resumes" / "Aarav_Sharma_Test_Automation.pdf"
    if sample_pdf.exists():
        text = extract_text(sample_pdf)
        assert "AARAV SHARMA" in text
        assert "electronics" in text.lower()

    clf = load_classifier()
    if clf is not None:
        cat, conf = predict_category("Python PyTorch BERT NLP Transformers machine learning engineer", clf)
        assert isinstance(cat, str) and len(cat) > 0
        assert conf > 0.0


def test_fastapi_endpoints():
    assert health_check()["status"] == "ok"

    screen_body = screen_resumes(
        ScreenRequest(
            job_description="Required Skills: Python, SQL, Machine Learning. 2+ years experience.",
            engine="tfidf",
            blind_mode=False,
            candidates=[
                CandidateInput(name="Alice", text="3 years experience with Python, SQL, Machine Learning, Pandas. Improved accuracy by 20%."),
                CandidateInput(name="Bob", text="1 year experience in graphic design and marketing."),
            ],
        )
    )
    assert screen_body["results"][0]["candidate_name"] == "Alice"
    assert screen_body["results"][0]["rank"] == 1
    assert "ats_score" in screen_body["results"][0]
    assert "interview_questions" in screen_body["results"][0]

    audit_body = audit_single_resume(
        AuditRequest(resume_text="Summary: Data Analyst with SQL and Python. Built dashboards cutting reporting time by 30%. Email: a@b.com")
    )
    assert audit_body["ats_score"] > 0
    assert "30%" in audit_body["quantified_impacts"]

    interview_body = build_interview_guide(
        InterviewRequest(
            job_description="Required Skills: Python, SQL, Docker.",
            resume_text="3 years experience in Python and SQL.",
        )
    )
    assert "docker" in interview_body["missing_required_skills"]
    assert len(interview_body["interview_questions"]) == 3
