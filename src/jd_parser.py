"""Job description parsing for required/preferred skills, weights, and experience criteria."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from src.preprocessor import clean_text
from src.skill_extractor import extract_skills, extract_years_experience


@dataclass
class ParsedJobDescription:
    """Structured representation of a target job description."""

    raw_text: str
    cleaned_text: str
    role_title: str
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    all_skills: List[str] = field(default_factory=list)
    skill_weights: Dict[str, float] = field(default_factory=dict)
    min_years_experience: float = 0.0
    keywords: List[str] = field(default_factory=list)


_PREFERRED_HEADER_RE = re.compile(
    r"\b(?:preferred|nice to have|good to have|bonus|optional|plus|desirable)\b",
    re.IGNORECASE,
)
_REQUIRED_HEADER_RE = re.compile(
    r"\b(?:required|must have|mandatory|essential|minimum qualifications|core skills)\b",
    re.IGNORECASE,
)


def _extract_role_title(jd_text: str) -> str:
    """Infer a concise role title from the first descriptive line of the JD."""
    for line in jd_text.splitlines():
        stripped = line.strip(" -*•:\t")
        if not stripped:
            continue
        title_match = re.search(
            r"(?:role|position|job title|title)\s*[:\-]\s*(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if title_match:
            return title_match.group(1).strip()[:80]
        looking_match = re.search(
            r"looking for (?:an?|the)\s+([A-Za-z0-9 /&+-]{3,50}?)(?:\s+(?:with|who|to)\b|[.,]|$)",
            stripped,
            flags=re.IGNORECASE,
        )
        if looking_match:
            return looking_match.group(1).strip()
        if len(stripped.split()) <= 8:
            return stripped[:80]
        break
    return "Target Role"


def parse_job_description(
    jd_text: str,
    custom_weights: Dict[str, float] | None = None,
    extra_skills: List[str] | None = None,
) -> ParsedJobDescription:
    """Parse job description text into required/preferred skills, weights, and experience rules."""
    if not jd_text or not jd_text.strip():
        return ParsedJobDescription(
            raw_text="",
            cleaned_text="",
            role_title="Target Role",
        )

    lines = jd_text.splitlines()
    required_chunks: list[str] = []
    preferred_chunks: list[str] = []
    mode = "required"

    for line in lines:
        if _PREFERRED_HEADER_RE.search(line):
            mode = "preferred"
        elif _REQUIRED_HEADER_RE.search(line):
            mode = "required"

        if mode == "preferred":
            preferred_chunks.append(line)
        else:
            required_chunks.append(line)

    req_skills = extract_skills("\n".join(required_chunks), extra_skills=extra_skills)
    pref_only_raw = extract_skills("\n".join(preferred_chunks), extra_skills=extra_skills)
    pref_skills = [s for s in pref_only_raw if s not in req_skills]

    # Fallback: if the JD placed everything under a single generic heading, treat all extracted skills as required.
    all_skills = sorted(set(req_skills) | set(pref_skills))
    if not req_skills and all_skills:
        req_skills = list(all_skills)
        pref_skills = []

    skill_weights: Dict[str, float] = {}
    for skill in req_skills:
        skill_weights[skill] = 2.0
    for skill in pref_skills:
        skill_weights[skill] = 1.0

    if custom_weights:
        for skill, weight in custom_weights.items():
            key = skill.strip().lower()
            if key in skill_weights or weight > 0:
                skill_weights[key] = float(weight)
                if key not in all_skills:
                    all_skills.append(key)
                    req_skills.append(key)

    all_skills = sorted(set(all_skills))
    cleaned = clean_text(jd_text, remove_stopwords=True)
    keywords = list(dict.fromkeys(cleaned.split()))[:25]

    return ParsedJobDescription(
        raw_text=jd_text,
        cleaned_text=cleaned,
        role_title=_extract_role_title(jd_text),
        required_skills=sorted(set(req_skills)),
        preferred_skills=sorted(set(pref_skills)),
        all_skills=all_skills,
        skill_weights=skill_weights,
        min_years_experience=extract_years_experience(jd_text),
        keywords=keywords,
    )

