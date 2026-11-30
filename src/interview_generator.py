"""Role-aware technical and skill-gap interview question generator."""

from __future__ import annotations

from typing import Dict, List, Sequence

# Targeted technical probe templates for common skills.
_SKILL_QUESTIONS: Dict[str, str] = {
    "python": "Walk through how you structure modular Python code, handle exceptions, and optimize data-processing bottlenecks.",
    "sql": "How do you optimize slow analytical SQL queries (indexes, CTEs, window functions, or query plans)?",
    "machine learning": "Explain how you prevent data leakage and choose evaluation metrics when classes are imbalanced.",
    "deep learning": "How do you diagnose overfitting vs. underfitting in deep neural networks and tune regularization?",
    "nlp": "Compare TF-IDF representations with dense transformer embeddings—when would you pick one over the other?",
    "bert": "How do sentence-transformer embeddings compute semantic similarity, and what are their latency/memory trade-offs?",
    "scikit-learn": "Why is a Scikit-learn Pipeline important during cross-validation, and how do you avoid preprocessing leakage?",
    "pytorch": "Explain the PyTorch training loop (`zero_grad`, `backward`, `step`) and how you switch between train and eval modes.",
    "tensorflow": "How do you build input data pipelines (`tf.data`) and serialize a TensorFlow model for production inference?",
    "spacy": "How do you customize a spaCy pipeline (`PhraseMatcher` or `EntityRuler`) for domain-specific entity extraction?",
    "fastapi": "How do Pydantic validation, dependency injection, and async endpoints improve FastAPI microservice reliability?",
    "docker": "How do you write a multi-stage Dockerfile to minimize image size and keep builds reproducible?",
    "kubernetes": "Explain how readiness/liveness probes and horizontal pod autoscaling keep ML/API services resilient.",
    "aws": "Which AWS services would you choose to host a containerized ML screening API and store uploaded resumes securely?",
    "testing": "How do you design a test pyramid (unit, integration, regression) to catch defects early in releases?",
    "automation": "Describe an end-to-end test automation framework you built and how you stabilized flaky test cases.",
    "pytest": "How do you use pytest fixtures, parametrization, and mocking to test data pipelines cleanly?",
    "electronics": "Describe your diagnostic workflow when validating hardware/electronics assemblies under boundary conditions.",
    "circuit design": "What tools and verification steps do you use to debug signal integrity or power issues on a circuit board?",
    "system validation": "How do you translate system specifications into measurable validation test plans and pass/fail criteria?",
    "debugging": "Walk through the toughest production or hardware defect you diagnosed—what tools and hypotheses led to root cause?",
    "troubleshooting": "When an automated test bench fails intermittently, how do you isolate software vs. hardware causes?",
    "tcp/ip": "Explain how you inspect packet drops, latency spikes, or handshake failures using TCP/IP tools like Wireshark.",
    "power bi": "How do you design a star-schema data model and DAX measures in Power BI for fast executive dashboards?",
    "tableau": "When would you use LOD expressions or context filters in Tableau, and how do you optimize workbook speed?",
    "postgresql": "Compare B-tree vs. GIN indexes in PostgreSQL and explain how you handle transactional integrity.",
    "ci/cd": "Describe how you structure automated testing, linting, and deployment gates in a CI/CD pipeline.",
}


def generate_interview_questions(
    role_title: str,
    matched_skills: Sequence[str],
    missing_required: Sequence[str],
    missing_preferred: Sequence[str],
    years_experience: float = 0.0,
    max_questions: int = 6,
) -> Dict[str, List[str]]:
    """Generate categorized interview questions tailored to strengths, gaps, and seniority."""
    technical_verification: List[str] = []
    skill_gap_probes: List[str] = []

    for skill in matched_skills:
        key = skill.lower()
        if key in _SKILL_QUESTIONS:
            technical_verification.append(f"[{skill}] {_SKILL_QUESTIONS[key]}")
        else:
            technical_verification.append(
                f"[{skill}] Describe a real project where you applied {skill}—what trade-offs did you make and what was the outcome?"
            )
        if len(technical_verification) >= max(2, max_questions // 2):
            break

    for gap in list(missing_required) + list(missing_preferred):
        priority = "Required Gap" if gap in missing_required else "Preferred Gap"
        skill_gap_probes.append(
            f"[{priority}: {gap}] This {role_title} role uses {gap}. What related tools have you used, and how would you ramp up on {gap} in your first 30 days?"
        )
        if len(skill_gap_probes) >= max(2, max_questions // 2):
            break

    if years_experience >= 3.0:
        scenario_question = (
            f"[Seniority / Architecture] With {years_experience:.1f}+ years of experience, tell us about a time you mentored teammates, improved system reliability, or resolved an ambiguous technical bottleneck."
        )
    else:
        scenario_question = (
            f"[Growth & Ownership] Tell us about a complex technical problem you solved independently in a {role_title} project and how you verified your solution."
        )

    return {
        "Technical Verification (Matched Skills)": technical_verification,
        "Skill-Gap & Ramp-Up Probes": skill_gap_probes,
        "Role & Experience Scenario": [scenario_question],
    }

