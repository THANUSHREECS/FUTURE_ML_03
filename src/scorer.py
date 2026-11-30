"""Hybrid semantic + weighted skill scoring, ATS audit, interview prep, and explainability engine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.interview_generator import generate_interview_questions
from src.jd_parser import ParsedJobDescription, parse_job_description
from src.preprocessor import clean_text
from src.resume_auditor import audit_resume
from src.skill_extractor import CandidateProfile, extract_candidate_profile

_BERT_MODEL = None
_BERT_UNAVAILABLE = False


def is_bert_available() -> bool:
    """Return True if sentence-transformers is installed and loadable."""
    global _BERT_UNAVAILABLE
    if _BERT_UNAVAILABLE:
        return False
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        _BERT_UNAVAILABLE = True
        return False


def get_bert_model(model_name: str = "all-MiniLM-L6-v2"):
    """Lazily load and cache SentenceTransformer model; returns None if unavailable/offline."""
    global _BERT_MODEL, _BERT_UNAVAILABLE
    if _BERT_MODEL is not None:
        return _BERT_MODEL
    if _BERT_UNAVAILABLE:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        _BERT_MODEL = SentenceTransformer(model_name)
        return _BERT_MODEL
    except Exception:
        _BERT_UNAVAILABLE = True
        return None


def compute_tfidf_similarity(resumes_cleaned: Sequence[str], job_cleaned: str) -> np.ndarray:
    """Compute calibrated TF-IDF (1-2 gram) + LSA latent semantic cosine similarity in [0, 1]."""
    if not resumes_cleaned:
        return np.array([], dtype=float)
    if not job_cleaned.strip():
        return np.zeros(len(resumes_cleaned), dtype=float)

    corpus = [job_cleaned] + [r if r.strip() else "empty" for r in resumes_cleaned]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    lexical_sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    # Blend with TruncatedSVD (Latent Semantic Analysis) when enough documents/features exist.
    n_docs, n_feats = matrix.shape
    if n_docs >= 4 and n_feats >= 12:
        n_comp = min(24, n_docs - 1, n_feats - 1)
        if n_comp >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            lsa_vecs = svd.fit_transform(matrix)
            lsa_sims = cosine_similarity(lsa_vecs[0:1], lsa_vecs[1:]).flatten()
            blended = 0.70 * lexical_sims + 0.30 * np.clip(lsa_sims, 0.0, 1.0)
        else:
            blended = lexical_sims
    else:
        blended = lexical_sims

    # Square-root calibration for sparse TF-IDF vectors while preserving monotonic rank order.
    calibrated = np.array([math.sqrt(max(0.0, min(1.0, float(s)))) for s in blended], dtype=float)
    return calibrated


def compute_bert_similarity(
    resumes_raw: Sequence[str],
    job_raw: str,
    model_name: str = "all-MiniLM-L6-v2",
) -> Tuple[np.ndarray, str]:
    """Compute BERT cosine similarity if available, otherwise fall back cleanly to TF-IDF + LSA."""
    model = get_bert_model(model_name=model_name)
    if model is not None:
        try:
            from sentence_transformers import util

            job_emb = model.encode(job_raw, convert_to_tensor=True)
            resume_emb = model.encode(list(resumes_raw), convert_to_tensor=True)
            scores = util.cos_sim(job_emb, resume_emb)[0].cpu().numpy()
            clipped = np.clip(scores.astype(float), 0.0, 1.0)
            return clipped, f"BERT ({model_name})"
        except Exception:
            pass

    cleaned_resumes = [clean_text(r) for r in resumes_raw]
    cleaned_job = clean_text(job_raw)
    return compute_tfidf_similarity(cleaned_resumes, cleaned_job), "TF-IDF + LSA (Scikit-learn)"


def skill_gap(candidate_skills: Sequence[str], job_skills: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Return (matched_skills, missing_skills) preserving job skill order."""
    cand_set = {s.lower() for s in candidate_skills}
    matched = [s for s in job_skills if s.lower() in cand_set]
    missing = [s for s in job_skills if s.lower() not in cand_set]
    return matched, missing


def compute_weighted_skill_score(
    candidate_skills: Sequence[str],
    skill_weights: Dict[str, float],
) -> Tuple[float, List[str], List[str]]:
    """Compute weighted skill coverage percentage (0-100) and matched/missing lists."""
    if not skill_weights:
        return 0.0, [], []
    cand_set = {s.lower() for s in candidate_skills}
    total_weight = sum(max(0.0, float(w)) for w in skill_weights.values())
    if total_weight <= 0:
        return 0.0, [], list(skill_weights.keys())

    matched: List[str] = []
    missing: List[str] = []
    matched_weight = 0.0
    for skill, weight in skill_weights.items():
        if skill.lower() in cand_set:
            matched.append(skill)
            matched_weight += max(0.0, float(weight))
        else:
            missing.append(skill)

    score = round((matched_weight / total_weight) * 100.0, 2)
    return score, matched, missing


def compute_experience_score(candidate_years: float, required_years: float) -> float:
    """Score candidate years of experience against the JD requirement (0-100)."""
    if required_years <= 0:
        return 100.0 if candidate_years > 0 else 75.0
    if candidate_years <= 0:
        return 0.0
    return round(min(100.0, (candidate_years / required_years) * 100.0), 2)


def classify_fit_tier(score: float) -> Tuple[str, str]:
    """Map composite score to human-friendly fit tier and hiring recommendation."""
    if score >= 75.0:
        return "Strong Fit", "Shortlist for Technical Interview"
    if score >= 50.0:
        return "Moderate Fit", "Consider for Phone Screen"
    return "Low Fit", "Hold / Upskilling Needed"


def _anonymize_preview(raw_text: str) -> str:
    """Mask emails and personal URLs when blind screening mode is active."""
    masked = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL REDACTED]", raw_text or "")
    masked = re.sub(r"https?://\S+", "[LINK REDACTED]", masked)
    return masked


@dataclass
class ScreeningResult:
    """Complete scored, audited, and explained screening output for one candidate."""

    rank: int
    candidate_name: str
    original_name: str
    final_score: float
    semantic_score: float
    skill_score: float
    experience_score: float
    ats_score: float
    fit_tier: str
    recommendation: str
    predicted_category: str
    years_experience: float
    education_level: str
    candidate_skills: List[str] = field(default_factory=list)
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    missing_required_skills: List[str] = field(default_factory=list)
    missing_preferred_skills: List[str] = field(default_factory=list)
    extra_skills: List[str] = field(default_factory=list)
    quantified_impacts: List[str] = field(default_factory=list)
    action_verbs_used: List[str] = field(default_factory=list)
    ats_tips: List[str] = field(default_factory=list)
    interview_questions: Dict[str, List[str]] = field(default_factory=dict)
    explanation_summary: str = ""
    strengths: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    raw_preview: str = ""
    engine_used: str = ""


def _build_explanation(
    candidate_name: str,
    final_score: float,
    semantic_score: float,
    skill_score: float,
    ats_score: float,
    profile: CandidateProfile,
    jd: ParsedJobDescription,
    matched: List[str],
    missing_req: List[str],
    missing_pref: List[str],
    extra: List[str],
    quantified_impacts: List[str],
) -> Tuple[str, List[str], List[str]]:
    """Build transparent, recruiter-ready explanation text, strengths, and gaps."""
    strengths: List[str] = []
    gaps: List[str] = []

    if matched:
        high_priority = [s for s in matched if jd.skill_weights.get(s, 1.0) >= 2.0]
        if high_priority:
            strengths.append(f"Matches core required skills: {', '.join(high_priority)}")
        other_matched = [s for s in matched if s not in high_priority]
        if other_matched:
            strengths.append(f"Matches additional JD skills: {', '.join(other_matched)}")
    else:
        gaps.append("None of the explicit JD target skills were detected in the resume.")

    if semantic_score >= 65.0:
        strengths.append(f"Strong contextual & domain alignment with the JD ({semantic_score:.1f}%).")
    elif semantic_score >= 45.0:
        strengths.append(f"Moderate contextual overlap with the JD ({semantic_score:.1f}%).")
    else:
        gaps.append(f"Low contextual overlap with the target role description ({semantic_score:.1f}%).")

    if jd.min_years_experience > 0:
        if profile.years_experience >= jd.min_years_experience:
            strengths.append(
                f"Meets experience target ({profile.years_experience:.1f} yrs detected vs {jd.min_years_experience:.1f}+ yrs required)."
            )
        elif profile.years_experience > 0:
            gaps.append(
                f"Below target experience ({profile.years_experience:.1f} yrs detected vs {jd.min_years_experience:.1f}+ yrs required)."
            )
        else:
            gaps.append(f"No explicit years of experience stated ({jd.min_years_experience:.1f}+ yrs required).")
    elif profile.years_experience > 0:
        strengths.append(f"Brings {profile.years_experience:.1f} years of stated experience.")

    if quantified_impacts:
        strengths.append(f"Demonstrates measurable impact ({', '.join(quantified_impacts[:4])}).")

    if profile.education_level != "Not Specified":
        strengths.append(f"Education detected: {profile.education_level}.")

    if extra:
        strengths.append(f"Additional transferable skills: {', '.join(extra[:6])}" + ("..." if len(extra) > 6 else ""))

    if missing_req:
        gaps.append(f"Missing critical/required skills: {', '.join(missing_req)}")
    if missing_pref:
        gaps.append(f"Missing preferred/bonus skills: {', '.join(missing_pref)}")

    tier, _ = classify_fit_tier(final_score)
    summary_parts = [
        f"{candidate_name} achieved a {final_score:.1f}% overall fit ({tier})",
        f"driven by {skill_score:.1f}% weighted skill coverage ({len(matched)}/{len(jd.all_skills)} JD skills matched)"
        if jd.all_skills else f"driven by {semantic_score:.1f}% contextual similarity",
        f"and {semantic_score:.1f}% text similarity (ATS readiness: {ats_score:.0f}/100).",
    ]
    if missing_req:
        summary_parts.append(f"Key gaps: {', '.join(missing_req[:4])}.")
    elif not missing_pref and jd.all_skills:
        summary_parts.append("Covers all listed JD skills.")

    return " ".join(summary_parts), strengths, gaps


def screen_candidates(
    candidates: Sequence[Tuple[str, str]],
    job_description: str,
    engine: str = "hybrid",
    custom_skill_weights: Dict[str, float] | None = None,
    extra_skills: List[str] | None = None,
    weight_skills: float = 0.50,
    weight_semantic: float = 0.35,
    weight_experience: float = 0.15,
    classifier=None,
    blind_mode: bool = False,
) -> Tuple[List[ScreeningResult], ParsedJobDescription, str]:
    """Screen, score, audit, rank, and explain all candidate resumes against a job description."""
    jd = parse_job_description(
        job_description,
        custom_weights=custom_skill_weights,
        extra_skills=extra_skills,
    )
    if not candidates:
        return [], jd, "None"

    original_names = [name for name, _ in candidates]
    raw_texts = [text or "" for _, text in candidates]
    cleaned_texts = [clean_text(t) for t in raw_texts]

    if engine == "tfidf":
        sim_scores = compute_tfidf_similarity(cleaned_texts, jd.cleaned_text)
        engine_used = "TF-IDF + LSA (Scikit-learn)"
    else:
        sim_scores, engine_used = compute_bert_similarity(raw_texts, jd.raw_text)

    total_w = max(1e-6, weight_skills + weight_semantic + weight_experience)
    w_skill = weight_skills / total_w
    w_sem = weight_semantic / total_w
    w_exp = weight_experience / total_w

    predicted_categories = ["N/A"] * len(raw_texts)
    if classifier is not None:
        try:
            predicted_categories = list(classifier.predict(cleaned_texts))
        except Exception:
            predicted_categories = ["N/A"] * len(raw_texts)

    unsorted_results: List[ScreeningResult] = []
    for idx, (orig_name, raw_text) in enumerate(zip(original_names, raw_texts)):
        display_name = f"Anonymous Candidate #{idx + 1:02d}" if blind_mode else orig_name
        profile = extract_candidate_profile(raw_text, extra_skills=extra_skills)
        audit = audit_resume(raw_text)
        semantic_pct = round(float(sim_scores[idx]) * 100.0, 2)

        if jd.skill_weights:
            skill_pct, matched, missing = compute_weighted_skill_score(
                profile.skills, jd.skill_weights
            )
        else:
            skill_pct = semantic_pct
            matched, missing = [], []

        exp_pct = compute_experience_score(profile.years_experience, jd.min_years_experience)
        final_score = round(
            (w_skill * skill_pct) + (w_sem * semantic_pct) + (w_exp * exp_pct),
            2,
        )

        missing_req = [s for s in missing if s in jd.required_skills]
        missing_pref = [s for s in missing if s in jd.preferred_skills]
        matched_lower = {s.lower() for s in matched}
        extra = [s for s in profile.skills if s.lower() not in matched_lower]

        tier, recommendation = classify_fit_tier(final_score)
        summary, strengths, gaps = _build_explanation(
            candidate_name=display_name,
            final_score=final_score,
            semantic_score=semantic_pct,
            skill_score=skill_pct,
            ats_score=audit.ats_score,
            profile=profile,
            jd=jd,
            matched=matched,
            missing_req=missing_req,
            missing_pref=missing_pref,
            extra=extra,
            quantified_impacts=audit.quantified_impacts,
        )
        questions = generate_interview_questions(
            role_title=jd.role_title,
            matched_skills=matched,
            missing_required=missing_req,
            missing_preferred=missing_pref,
            years_experience=profile.years_experience,
        )
        preview = _anonymize_preview(raw_text) if blind_mode else raw_text

        unsorted_results.append(
            ScreeningResult(
                rank=0,
                candidate_name=display_name,
                original_name=orig_name,
                final_score=final_score,
                semantic_score=semantic_pct,
                skill_score=skill_pct,
                experience_score=exp_pct,
                ats_score=audit.ats_score,
                fit_tier=tier,
                recommendation=recommendation,
                predicted_category=str(predicted_categories[idx]),
                years_experience=profile.years_experience,
                education_level=profile.education_level,
                candidate_skills=profile.skills,
                matched_skills=matched,
                missing_skills=missing,
                missing_required_skills=missing_req,
                missing_preferred_skills=missing_pref,
                extra_skills=extra,
                quantified_impacts=audit.quantified_impacts,
                action_verbs_used=audit.action_verbs_used,
                ats_tips=audit.improvement_tips,
                interview_questions=questions,
                explanation_summary=summary,
                strengths=strengths,
                gaps=gaps,
                raw_preview=preview[:2000],
                engine_used=engine_used,
            )
        )

    ranked = sorted(
        unsorted_results,
        key=lambda r: (r.final_score, r.skill_score, r.semantic_score),
        reverse=True,
    )
    for rank_idx, item in enumerate(ranked, start=1):
        item.rank = rank_idx
        if blind_mode:
            item.candidate_name = f"Anonymous Candidate #{rank_idx:02d}"
            item.explanation_summary = re.sub(
                r"^Anonymous Candidate #\d+",
                item.candidate_name,
                item.explanation_summary,
            )

    return ranked, jd, engine_used
