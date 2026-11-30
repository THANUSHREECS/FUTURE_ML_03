"""FastAPI REST service exposing the AI Resume Screening, ATS Audit, and Interview Prep APIs."""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.classifier import load_classifier
from src.interview_generator import generate_interview_questions
from src.jd_parser import parse_job_description
from src.resume_auditor import audit_resume
from src.scorer import screen_candidates, skill_gap
from src.skill_extractor import extract_candidate_profile

app = FastAPI(
    title="AI Resume Screening API",
    description="NLP skill extraction, ATS readiness audit, weighted matching, and interview question generation API.",
    version="2.0.0",
)


class CandidateInput(BaseModel):
    name: str = Field(..., description="Candidate identifier or filename")
    text: str = Field(..., description="Raw resume text")


class ScreenRequest(BaseModel):
    job_description: str = Field(..., min_length=10)
    candidates: List[CandidateInput]
    engine: str = Field(default="hybrid", description="'hybrid' (BERT if available) or 'tfidf'")
    custom_skill_weights: Optional[Dict[str, float]] = None
    blind_mode: bool = Field(default=False, description="Anonymize candidate names and emails")
    include_interview_questions: bool = Field(default=True)


class AuditRequest(BaseModel):
    resume_text: str = Field(..., min_length=10)


class InterviewRequest(BaseModel):
    job_description: str = Field(..., min_length=10)
    resume_text: str = Field(..., min_length=10)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "ai-resume-screening", "version": "2.0.0"}


@app.post("/screen")
def screen_resumes(payload: ScreenRequest) -> dict:
    classifier = load_classifier()
    ranked, jd, engine_used = screen_candidates(
        candidates=[(c.name, c.text) for c in payload.candidates],
        job_description=payload.job_description,
        engine=payload.engine,
        custom_skill_weights=payload.custom_skill_weights,
        classifier=classifier,
        blind_mode=payload.blind_mode,
    )
    return {
        "role_title": jd.role_title,
        "engine_used": engine_used,
        "blind_mode": payload.blind_mode,
        "required_skills": jd.required_skills,
        "preferred_skills": jd.preferred_skills,
        "results": [
            {
                "rank": r.rank,
                "candidate_name": r.candidate_name,
                "final_score": r.final_score,
                "fit_tier": r.fit_tier,
                "recommendation": r.recommendation,
                "skill_score": r.skill_score,
                "semantic_score": r.semantic_score,
                "experience_score": r.experience_score,
                "ats_score": r.ats_score,
                "predicted_category": r.predicted_category,
                "years_experience": r.years_experience,
                "education_level": r.education_level,
                "matched_skills": r.matched_skills,
                "missing_required_skills": r.missing_required_skills,
                "missing_preferred_skills": r.missing_preferred_skills,
                "quantified_impacts": r.quantified_impacts,
                "ats_tips": r.ats_tips,
                "explanation_summary": r.explanation_summary,
                "interview_questions": r.interview_questions if payload.include_interview_questions else {},
            }
            for r in ranked
        ],
    }


@app.post("/audit")
def audit_single_resume(payload: AuditRequest) -> dict:
    audit = audit_resume(payload.resume_text)
    profile = extract_candidate_profile(payload.resume_text)
    return {
        "ats_score": audit.ats_score,
        "word_count": audit.word_count,
        "years_experience": profile.years_experience,
        "education_level": profile.education_level,
        "skills": profile.skills,
        "sections_found": audit.sections_found,
        "sections_missing": audit.sections_missing,
        "quantified_impacts": audit.quantified_impacts,
        "action_verbs_used": audit.action_verbs_used,
        "improvement_tips": audit.improvement_tips,
    }


@app.post("/interview-questions")
def build_interview_guide(payload: InterviewRequest) -> dict:
    jd = parse_job_description(payload.job_description)
    profile = extract_candidate_profile(payload.resume_text)
    matched, missing = skill_gap(profile.skills, jd.all_skills)
    missing_req = [s for s in missing if s in jd.required_skills]
    missing_pref = [s for s in missing if s in jd.preferred_skills]
    questions = generate_interview_questions(
        role_title=jd.role_title,
        matched_skills=matched,
        missing_required=missing_req,
        missing_preferred=missing_pref,
        years_experience=profile.years_experience,
    )
    return {
        "role_title": jd.role_title,
        "matched_skills": matched,
        "missing_required_skills": missing_req,
        "missing_preferred_skills": missing_pref,
        "interview_questions": questions,
    }
