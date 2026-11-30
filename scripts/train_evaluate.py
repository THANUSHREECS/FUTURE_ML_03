"""Train and evaluate the ML resume category classifier and benchmark the screening ranker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import train_and_evaluate_classifier
from src.scorer import screen_candidates

DATA_PATH = ROOT / "data" / "Resume.csv"
MODEL_PATH = ROOT / "models" / "resume_classifier.joblib"
REPORTS_DIR = ROOT / "reports"
JD_PATH = ROOT / "data" / "job_descriptions.json"


def save_confusion_matrix_plot(cm, labels, out_path: Path) -> None:
    """Save a crisp heatmap of the classifier confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Resume Category Classifier - Confusion Matrix (Test Split)")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_category_distribution_plot(dataset_path: Path, out_path: Path) -> None:
    """Save a bar chart showing resume count per job category."""
    df = pd.read_csv(dataset_path)
    counts = df["Category"].value_counts()
    plt.figure(figsize=(9, 4.5))
    sns.barplot(x=counts.values, y=counts.index, palette="viridis", hue=counts.index, legend=False)
    plt.title("Resume Dataset Distribution by Category")
    plt.xlabel("Number of Resumes")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def benchmark_ranking(dataset_path: Path, jd_path: Path) -> dict:
    """Evaluate ranking precision@5: verify top-ranked resumes align with target job categories."""
    df = pd.read_csv(dataset_path)
    jds = json.loads(jd_path.read_text(encoding="utf-8"))
    mapping = {
        "Test & Automation Engineer": "Test & QA Engineering",
        "Machine Learning Engineer": "Machine Learning",
        "Data Scientist": "Data Science",
        "Backend Software Engineer": "Software Engineering",
        "Data Analyst": "Data Analytics",
    }

    candidates = [
        (f"ID-{row['ID']} ({row['Category']})", row["Resume_str"])
        for _, row in df.iterrows()
    ]
    benchmark_results = {}
    for role_key, expected_category in mapping.items():
        jd_text = jds[role_key]["description"]
        ranked, _, engine_used = screen_candidates(candidates, jd_text, engine="tfidf")
        top_5 = ranked[:5]
        hits = sum(1 for item in top_5 if expected_category in item.candidate_name)
        benchmark_results[role_key] = {
            "expected_category": expected_category,
            "precision_at_5": round(hits / 5.0, 2),
            "top_1_candidate": top_5[0].candidate_name,
            "top_1_score": top_5[0].final_score,
            "engine_used": engine_used,
        }
    return benchmark_results


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = train_and_evaluate_classifier(DATA_PATH, MODEL_PATH)
    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        metrics["categories"],
        REPORTS_DIR / "confusion_matrix.png",
    )
    save_category_distribution_plot(DATA_PATH, REPORTS_DIR / "category_distribution.png")
    ranking_bench = benchmark_ranking(DATA_PATH, JD_PATH)

    summary = {
        "classifier_metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
        "ranking_benchmark": ranking_bench,
    }
    (REPORTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Classifier Evaluation:")
    print(f"  Accuracy : {metrics['test_accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['test_f1_macro']:.4f}")
    print(f"  5-Fold CV F1: {metrics['cv_f1_macro_mean']:.4f} +/- {metrics['cv_f1_macro_std']:.4f}")
    print("\nRanking Precision@5 Benchmark:")
    for role, res in ranking_bench.items():
        print(f"  {role}: P@5={res['precision_at_5']} | Top-1={res['top_1_candidate']} ({res['top_1_score']}%)")


if __name__ == "__main__":
    main()

