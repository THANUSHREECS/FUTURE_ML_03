"""Backwards-compatible facade exporting core NLP, skill extraction, audit, interview prep, and scoring helpers."""

from src.interview_generator import generate_interview_questions
from src.jd_parser import parse_job_description
from src.preprocessor import clean_text, extract_text, extract_text_from_docx, extract_text_from_pdf
from src.resume_auditor import audit_resume
from src.scorer import (
    compute_bert_similarity,
    compute_tfidf_similarity,
    screen_candidates,
    skill_gap,
)
from src.skill_extractor import (
    ALL_CANONICAL_SKILLS as SKILL_DB,
    extract_candidate_profile,
    extract_skills,
)

__all__ = [
    "SKILL_DB",
    "audit_resume",
    "clean_text",
    "compute_bert_similarity",
    "compute_tfidf_similarity",
    "extract_candidate_profile",
    "extract_skills",
    "extract_text",
    "extract_text_from_docx",
    "extract_text_from_pdf",
    "generate_interview_questions",
    "parse_job_description",
    "screen_candidates",
    "skill_gap",
]
