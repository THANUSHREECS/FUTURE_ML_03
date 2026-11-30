"""NLP-based skill extraction, taxonomy mapping, and candidate metadata parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from src.preprocessor import get_spacy_nlp, normalize_for_skill_matching

try:
    from spacy.matcher import PhraseMatcher
except ImportError:  # pragma: no cover
    PhraseMatcher = None


# Categorized canonical skills covering software, AI/ML, data, cloud/DevOps, QA/hardware, and core skills.
SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "c", "c++", "c#", "javascript", "typescript",
        "go", "rust", "r", "sql", "bash", "scala", "matlab",
    ],
    "Machine Learning & AI": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "generative ai", "llm", "transformers", "bert", "scikit-learn",
        "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "opencv",
        "spacy", "nltk", "hugging face", "langchain", "rag",
        "feature engineering", "model evaluation", "neural networks",
    ],
    "Data Science & Analytics": [
        "data science", "data analysis", "pandas", "numpy", "scipy",
        "matplotlib", "seaborn", "plotly", "power bi", "tableau", "excel",
        "statistics", "a/b testing", "etl", "data visualization",
        "exploratory data analysis", "predictive modeling",
    ],
    "Databases & Big Data": [
        "mysql", "postgresql", "mongodb", "sqlite", "redis",
        "elasticsearch", "snowflake", "bigquery", "spark", "hadoop", "kafka",
    ],
    "Web & API Engineering": [
        "fastapi", "flask", "django", "streamlit", "react", "node.js",
        "rest api", "graphql", "microservices", "html", "css",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd",
        "git", "github actions", "terraform", "linux", "unix", "jenkins",
    ],
    "Testing, QA & Core Engineering": [
        "automation", "testing", "unit testing", "pytest", "selenium",
        "playwright", "system validation", "troubleshooting", "debugging",
        "electronics", "circuit design", "embedded systems", "networking",
        "tcp/ip", "routing", "switching", "wireshark",
    ],
    "Delivery & Collaboration": [
        "agile", "scrum", "project management", "stakeholder management",
        "problem solving", "communication", "leadership",
    ],
}

# Surface aliases mapped to canonical skill names.
SKILL_ALIASES: Dict[str, str] = {
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "ml": "machine learning",
    "dl": "deep learning",
    "natural language processing": "nlp",
    "large language models": "llm",
    "large language model": "llm",
    "llms": "llm",
    "genai": "generative ai",
    "sentence-transformers": "transformers",
    "huggingface": "hugging face",
    "eda": "exploratory data analysis",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "restful api": "rest api",
    "rest apis": "rest api",
    "powerbi": "power bi",
    "ms excel": "excel",
    "pyspark": "spark",
    "apache spark": "spark",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "circuit": "circuit design",
    "circuits": "circuit design",
    "qa testing": "testing",
    "software testing": "testing",
    "electronics testing": "electronics",
    "manual testing": "testing",
    "automated testing": "automation",
    "test automation": "automation",
    "c/c++": "c++",
    "r programming": "r",
    "r language": "r",
}

ALL_CANONICAL_SKILLS: List[str] = sorted(
    {skill for skills in SKILL_TAXONOMY.values() for skill in skills}
)

SKILL_TO_CATEGORY: Dict[str, str] = {
    skill: category
    for category, skills in SKILL_TAXONOMY.items()
    for skill in skills
}

# Compile boundary-safe patterns for all canonical skills + aliases (excluding single-letter ambiguous terms handled specially).
_AMBIGUOUS_SINGLE_CHAR = {"c", "r"}


def _build_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    # Allow flexible whitespace/hyphens inside multi-word terms.
    escaped = escaped.replace(r"\ ", r"[\s-]+")
    # Allow sentence-ending periods (e.g. "Python and SQL.") while blocking dotted identifiers (e.g. "node.js").
    return re.compile(rf"(?<![a-z0-9+#.]){escaped}(?![a-z0-9+#]|\.[a-z0-9])", re.IGNORECASE)


_TERM_PATTERNS: List[tuple[re.Pattern[str], str]] = []
for _canonical in ALL_CANONICAL_SKILLS:
    if _canonical not in _AMBIGUOUS_SINGLE_CHAR:
        _TERM_PATTERNS.append((_build_pattern(_canonical), _canonical))

for _alias, _canonical in SKILL_ALIASES.items():
    if _alias not in _AMBIGUOUS_SINGLE_CHAR:
        _TERM_PATTERNS.append((_build_pattern(_alias), _canonical))

# Strict context patterns for single-character languages "C" and "R" to avoid false positives.
_SINGLE_CHAR_PATTERNS: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|[\s,;/|(])c(?=\s*(?:,|/|\||;|\)|programming|language|and\s+c\+\+|/\s*c\+\+))", re.IGNORECASE), "c"),
    (re.compile(r"\b(?:c\s+programming|c\s+language|embedded\s+c|ansi\s+c)\b", re.IGNORECASE), "c"),
    (re.compile(r"(?:^|[\s,;/|(])c\+\+(?=$|[\s,;/|).])", re.IGNORECASE), "c"),  # C/C++ implies C familiarity only if listed alongside? Wait: handle C/C++ carefully below.
    (re.compile(r"\b(?:r\s+programming|r\s+language|r\s+studio|rstudio)\b", re.IGNORECASE), "r"),
    (re.compile(r"(?:skills|languages|technologies|tools)\s*[:\-][^\n]*?(?<![a-z0-9])r(?![a-z0-9+#.])", re.IGNORECASE), "r"),
]
# Remove the c++ -> c rule above so pure "C++" doesn't falsely add "c" unless "c/c++" or explicit "c" is written.
_SINGLE_CHAR_PATTERNS = [
    (re.compile(r"(?:^|[\s,;/|(])c(?=\s*(?:,|/|;|\)|programming|language|/\s*c\+\+))", re.IGNORECASE), "c"),
    (re.compile(r"\b(?:c\s+programming|c\s+language|embedded\s+c|ansi\s+c|c/c\+\+)\b", re.IGNORECASE), "c"),
    (re.compile(r"\b(?:r\s+programming|r\s+language|rstudio|r\s+studio)\b", re.IGNORECASE), "r"),
    (re.compile(r"(?:skills|languages|stack)\s*[:\-][^\n]*?(?<![a-z0-9+#.])r(?![a-z0-9+#.])", re.IGNORECASE), "r"),
]

_SPACY_PHRASE_MATCHER = None


def _get_spacy_phrase_matcher():
    """Build and cache a spaCy PhraseMatcher over multi-word canonical skills."""
    global _SPACY_PHRASE_MATCHER
    if _SPACY_PHRASE_MATCHER is not None:
        return _SPACY_PHRASE_MATCHER
    nlp = get_spacy_nlp()
    if nlp is None or PhraseMatcher is None:
        return None
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    multi_word = [s for s in ALL_CANONICAL_SKILLS if " " in s]
    matcher.add("SKILLS", [nlp.make_doc(skill) for skill in multi_word])
    _SPACY_PHRASE_MATCHER = (nlp, matcher)
    return _SPACY_PHRASE_MATCHER


@dataclass
class CandidateProfile:
    """Structured information extracted from a resume."""

    skills: List[str] = field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)
    years_experience: float = 0.0
    education_level: str = "Not Specified"
    email: str = ""
    word_count: int = 0


def extract_skills(text: str, extra_skills: List[str] | None = None) -> List[str]:
    """Extract canonical skills using boundary-safe regex patterns and spaCy PhraseMatcher."""
    if not text:
        return []

    normalized = normalize_for_skill_matching(text)
    found: set[str] = set()

    for pattern, canonical in _TERM_PATTERNS:
        if pattern.search(normalized):
            found.add(canonical)

    for pattern, canonical in _SINGLE_CHAR_PATTERNS:
        if pattern.search(text):
            found.add(canonical)

    # Also match with spaCy PhraseMatcher if available for multi-word phrase verification.
    spacy_bundle = _get_spacy_phrase_matcher()
    if spacy_bundle is not None:
        nlp, matcher = spacy_bundle
        doc = nlp(normalized)
        for _, start, end in matcher(doc):
            phrase = doc[start:end].text.lower()
            if phrase in SKILL_TO_CATEGORY:
                found.add(phrase)

    if extra_skills:
        for custom in extra_skills:
            clean_custom = custom.strip().lower()
            if clean_custom and _build_pattern(clean_custom).search(normalized):
                found.add(clean_custom)

    return sorted(found)


def group_skills_by_category(skills: List[str]) -> Dict[str, List[str]]:
    """Group extracted skills by their domain category."""
    grouped: Dict[str, List[str]] = {}
    for skill in skills:
        category = SKILL_TO_CATEGORY.get(skill, "Custom / Other")
        grouped.setdefault(category, []).append(skill)
    return grouped


def extract_years_experience(text: str) -> float:
    """Estimate total years of experience mentioned in resume text."""
    if not text:
        return 0.0

    explicit_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp|in\b|working\b)?",
        text,
        flags=re.IGNORECASE,
    )
    candidates = [float(val) for val in explicit_matches if 0.0 < float(val) <= 45.0]
    if candidates:
        return max(candidates)

    # Fallback: estimate from year ranges like "2021 - 2025" or "2022 - Present".
    year_ranges = re.findall(r"\b(20\d{2}|19\d{2})\s*[-–to]+\s*(20\d{2}|present|current)\b", text, flags=re.IGNORECASE)
    total_span = 0.0
    for start_str, end_str in year_ranges:
        start_yr = int(start_str)
        end_yr = 2026 if end_str.lower() in {"present", "current"} else int(end_str)
        if 0 <= (end_yr - start_yr) <= 30:
            total_span += (end_yr - start_yr)
    return round(min(total_span, 30.0), 1)


def extract_education_level(text: str) -> str:
    """Detect highest education credential mentioned in resume text."""
    if not text:
        return "Not Specified"
    lowered = text.lower()
    if re.search(r"\b(?:ph\.?d|doctorate|doctoral)\b", lowered):
        return "PhD / Doctorate"
    if re.search(r"\b(?:m\.?tech|m\.?s\.?|m\.?sc|master(?:'s)?|mba|mca)\b", lowered):
        return "Master's Degree"
    if re.search(r"\b(?:b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc|bachelor(?:'s)?|bca)\b", lowered):
        return "Bachelor's Degree"
    if re.search(r"\b(?:diploma|associate degree)\b", lowered):
        return "Diploma / Associate"
    return "Not Specified"


def extract_candidate_profile(text: str, extra_skills: List[str] | None = None) -> CandidateProfile:
    """Extract skills, experience, education, and contact metadata from raw resume text."""
    skills = extract_skills(text, extra_skills=extra_skills)
    email_match = re.search(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", text or "")
    words = re.findall(r"\b\w+\b", text or "")
    return CandidateProfile(
        skills=skills,
        skills_by_category=group_skills_by_category(skills),
        years_experience=extract_years_experience(text),
        education_level=extract_education_level(text),
        email=email_match.group(0) if email_match else "",
        word_count=len(words),
    )

