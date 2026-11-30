"""ATS readiness auditor: evaluates resume structure, quantified impact, and action verbs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


_ACTION_VERBS = frozenset({
    "accelerated", "architected", "automated", "built", "collaborated", "created",
    "debugged", "decreased", "delivered", "deployed", "designed", "developed",
    "engineered", "enhanced", "established", "evaluated", "executed", "implemented",
    "improved", "increased", "integrated", "launched", "led", "managed", "migrated",
    "modeled", "optimized", "orchestrated", "performed", "predicted", "reduced",
    "refactored", "resolved", "scaled", "streamlined", "tested", "trained", "validated",
})

_SECTION_PATTERNS: Dict[str, re.Pattern[str]] = {
    "Summary / Profile": re.compile(r"\b(?:summary|objective|profile|about)\b", re.IGNORECASE),
    "Technical Skills": re.compile(r"\b(?:skills|technologies|tech stack|competencies)\b", re.IGNORECASE),
    "Experience": re.compile(r"\b(?:experience|employment|work history|projects)\b", re.IGNORECASE),
    "Education": re.compile(r"\b(?:education|academic|degree|university|college|b\.tech|b\.e\.|m\.tech|m\.sc|b\.sc)\b", re.IGNORECASE),
}

_IMPACT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%|\$\d+[\dkKmMbB+]*|\b\d+(?:\.\d+)?[kKmMbB]\+|\b\d+\s*(?:x|times|hrs|hours|mins|minutes|ms|seconds)\b|\b\d+\+\s*(?:roles|teams|benches|pipelines|records|models|projects))",
    re.IGNORECASE,
)


@dataclass
class ResumeAudit:
    """Structured ATS quality and impact evaluation for a single resume."""

    ats_score: float
    word_count: int
    sections_found: List[str] = field(default_factory=list)
    sections_missing: List[str] = field(default_factory=list)
    quantified_impacts: List[str] = field(default_factory=list)
    action_verbs_used: List[str] = field(default_factory=list)
    has_email: bool = False
    has_links: bool = False
    improvement_tips: List[str] = field(default_factory=list)


def audit_resume(raw_text: str) -> ResumeAudit:
    """Audit a resume for ATS completeness, measurable impact, and clarity."""
    text = raw_text or ""
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    sections_found: List[str] = []
    sections_missing: List[str] = []
    for section_name, pattern in _SECTION_PATTERNS.items():
        if pattern.search(text):
            sections_found.append(section_name)
        else:
            sections_missing.append(section_name)

    has_email = bool(re.search(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", text))
    has_links = bool(re.search(r"(?:github\.com|linkedin\.com|portfolio|https?://)", text, re.IGNORECASE))

    impacts = list(dict.fromkeys(m.strip() for m in _IMPACT_RE.findall(text)))
    lowered_words = {w.lower() for w in words}
    verbs = sorted(lowered_words & _ACTION_VERBS)

    # Compute transparent 0-100 ATS Readiness Score:
    # - Section completeness: up to 40 pts
    # - Contact & links: up to 15 pts
    # - Quantified impact metrics: up to 20 pts
    # - Action verbs: up to 15 pts
    # - Word count balance (80-900 words ideal): up to 10 pts
    sec_pts = (len(sections_found) / len(_SECTION_PATTERNS)) * 40.0
    contact_pts = (10.0 if has_email else 0.0) + (5.0 if has_links else 0.0)
    impact_pts = min(20.0, len(impacts) * 6.5)
    verb_pts = min(15.0, len(verbs) * 2.5)
    if 80 <= word_count <= 900:
        len_pts = 10.0
    elif 40 <= word_count < 80 or 900 < word_count <= 1300:
        len_pts = 6.0
    else:
        len_pts = 2.0

    ats_score = round(min(100.0, sec_pts + contact_pts + impact_pts + verb_pts + len_pts), 1)

    tips: List[str] = []
    if sections_missing:
        tips.append(f"Add clear section headings for: {', '.join(sections_missing)}.")
    if not impacts:
        tips.append("Include quantified achievements (e.g., 'reduced latency by 35%', 'automated 50+ test cases').")
    if len(verbs) < 3:
        tips.append("Use stronger action verbs (e.g., engineered, automated, optimized, deployed).")
    if not has_email:
        tips.append("Include a professional email address in the header.")
    if not has_links:
        tips.append("Add GitHub or LinkedIn profile links to strengthen technical credibility.")
    if word_count < 80:
        tips.append("Expand project and experience bullet points with concrete tools and outcomes.")

    return ResumeAudit(
        ats_score=ats_score,
        word_count=word_count,
        sections_found=sections_found,
        sections_missing=sections_missing,
        quantified_impacts=impacts[:8],
        action_verbs_used=verbs[:12],
        has_email=has_email,
        has_links=has_links,
        improvement_tips=tips,
    )

