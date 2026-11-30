"""Interactive Streamlit platform for AI Resume Screening, ATS Audit, and Interview Prep."""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import src.jd_parser as _jd_parser_mod
import src.preprocessor as _preproc_mod
import src.scorer as _scorer_mod
import src.skill_extractor as _skill_mod
from src.classifier import load_classifier

# Guard against stale submodule caches when Streamlit hot-reloads app.py mid-session.
if "blind_mode" not in inspect.signature(_scorer_mod.screen_candidates).parameters:
    importlib.reload(_preproc_mod)
    importlib.reload(_skill_mod)
    importlib.reload(_jd_parser_mod)
    importlib.reload(_scorer_mod)

parse_job_description = _jd_parser_mod.parse_job_description
extract_text = _preproc_mod.extract_text
classify_fit_tier = _scorer_mod.classify_fit_tier
compute_weighted_skill_score = _scorer_mod.compute_weighted_skill_score
is_bert_available = _scorer_mod.is_bert_available
screen_candidates = _scorer_mod.screen_candidates

ROOT = Path(__file__).resolve().parent
BANNER_PATH = ROOT / "assets" / "banner.png"
JD_PRESETS_PATH = ROOT / "data" / "job_descriptions.json"
SAMPLE_RESUMES_DIR = ROOT / "data" / "sample_resumes"
SAMPLE_CSV_PATH = ROOT / "data" / "Resume.csv"
EVAL_METRICS_PATH = ROOT / "reports" / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = ROOT / "reports" / "confusion_matrix.png"
CATEGORY_DIST_PATH = ROOT / "reports" / "category_distribution.png"

st.set_page_config(
    page_title="AI Resume Screening System | FUTURE_ML_03",
    page_icon=":material/psychology:",
    layout="wide",
)

if "shortlist_decisions" not in st.session_state:
    st.session_state["shortlist_decisions"] = {}


@st.cache_resource
def get_cached_classifier():
    """Load the trained ML resume category classifier once."""
    return load_classifier()


@st.cache_data(ttl=3600)
def load_preset_jds() -> Dict[str, dict]:
    """Load built-in job description presets."""
    if JD_PRESETS_PATH.exists():
        return json.loads(JD_PRESETS_PATH.read_text(encoding="utf-8"))
    return {}


def build_markdown_report(results, jd, engine_used: str, decisions: Dict[str, str]) -> str:
    """Create a recruiter-ready Markdown hiring packet including interview guides."""
    lines = [
        f"# AI Resume Screening Hiring Packet — {jd.role_title}",
        "",
        f"- **Scoring engine:** {engine_used}",
        f"- **Candidates screened:** {len(results)}",
        f"- **Required skills ({len(jd.required_skills)}):** {', '.join(jd.required_skills) or 'None parsed'}",
        f"- **Preferred skills ({len(jd.preferred_skills)}):** {', '.join(jd.preferred_skills) or 'None parsed'}",
        f"- **Minimum experience target:** {jd.min_years_experience:.1f}+ years"
        if jd.min_years_experience > 0
        else "- **Minimum experience target:** Not specified",
        "",
        "## Ranked shortlist & interview prep",
        "",
    ]
    for r in results:
        status = decisions.get(r.candidate_name, "Pending Review")
        lines.extend([
            f"### #{r.rank}. {r.candidate_name} — {r.final_score:.1f}% ({r.fit_tier}) | Decision: {status}",
            f"- **Recommendation:** {r.recommendation}",
            f"- **Breakdown:** Skill Match `{r.skill_score:.1f}%` | Similarity `{r.semantic_score:.1f}%` | Experience `{r.experience_score:.1f}%` | ATS Readiness `{r.ats_score:.0f}/100`",
            f"- **Predicted role:** {r.predicted_category} | **Experience:** {r.years_experience:.1f} yrs | **Education:** {r.education_level}",
            f"- **Summary:** {r.explanation_summary}",
            f"- **Matched skills:** {', '.join(r.matched_skills) or 'None'}",
            f"- **Missing required skills:** {', '.join(r.missing_required_skills) or 'None'}",
            f"- **Missing preferred skills:** {', '.join(r.missing_preferred_skills) or 'None'}",
            f"- **Quantified impact signals:** {', '.join(r.quantified_impacts) or 'None detected'}",
        ])
        if r.interview_questions:
            lines.append("- **Suggested interview questions:**")
            for q_cat, q_list in r.interview_questions.items():
                for q in q_list:
                    lines.append(f"  - *{q_cat}:* {q}")
        lines.append("")
    return "\n".join(lines)


def format_inline_badges(items: List[str], color: str, limit: int = 15) -> str:
    """Render a list of tags as clean Streamlit inline colored badges."""
    if not items:
        return "*None*"
    shown = [f":{color}-badge[{item}]" for item in items[:limit]]
    if len(items) > limit:
        shown.append(f":{color}-badge[+{len(items) - limit} more]")
    return " ".join(shown)


def render_header() -> None:
    """Display hero banner and concise platform summary."""
    if BANNER_PATH.exists():
        st.image(
            Image.open(BANNER_PATH),
            width="stretch",
            alt="AI Resume and Candidate Screening System Banner",
        )
    else:
        st.title(":material/psychology: AI Resume & Candidate Screening System")
    st.caption(
        "Future Interns ML Task 3 (2026) — NLP skill extraction, TF-IDF + LSA / BERT semantic matching, "
        "ATS readiness auditing, what-if skill simulation, and tailored interview preparation."
    )


def main() -> None:
    render_header()
    presets = load_preset_jds()
    classifier = get_cached_classifier()

    # ---------------------------
    # SIDEBAR CONFIGURATION
    # ---------------------------
    with st.sidebar:
        st.header(":material/tune: Screening controls")
        bert_ready = is_bert_available()
        engine_options = ["tfidf"] if not bert_ready else ["hybrid", "tfidf"]
        engine_labels = {
            "hybrid": "Hybrid BERT (all-MiniLM-L6-v2)",
            "tfidf": "TF-IDF + LSA (Scikit-learn)",
        }
        selected_engine = st.selectbox(
            "Similarity engine",
            options=engine_options,
            format_func=lambda k: engine_labels[k],
            help="Uses BERT embeddings when sentence-transformers is installed; TF-IDF + LSA runs 100% offline.",
        )

        blind_mode = st.toggle(
            "Blind screening mode",
            value=False,
            help="Anonymizes candidate names and redacts emails/links in previews to reduce unconscious hiring bias.",
        )

        st.subheader("Score component weights")
        w_skill = st.slider("Weighted skill match", 0.10, 0.80, 0.50, 0.05)
        w_sem = st.slider("Text / semantic similarity", 0.10, 0.80, 0.35, 0.05)
        w_exp = st.slider("Experience fit", 0.00, 0.50, 0.15, 0.05)

        extra_skills_raw = st.text_input(
            "Custom domain skills (comma-separated)",
            placeholder="e.g. matlab, labview, autocad",
        )
        extra_skills = [s.strip() for s in extra_skills_raw.split(",") if s.strip()]

        with st.expander(":material/info: How resumes are scored"):
            st.markdown(
                """
                1. **NLP extraction:** Parses PDF, DOCX, TXT, or CSV text while preserving tokens like `C++`, `TCP/IP`, and `CI/CD`.
                2. **Weighted skill coverage (`50%` default):** Evaluates JD Required (`2.0x`) vs. Preferred (`1.0x`) skills.
                3. **Semantic & lexical similarity (`35%` default):** Blends TF-IDF bigrams + LSA topic similarity (or BERT embeddings).
                4. **Experience fit (`15%` default):** Compares detected years of experience against the JD minimum.
                5. **ATS readiness audit (0–100):** Checks section headings, contact info, quantified impact metrics, and action verbs.
                """
            )

    # ---------------------------
    # STEP 1: JOB DESCRIPTION & SKILL WEIGHTS
    # ---------------------------
    with st.container(border=True):
        st.subheader(":material/work: 1. Target job description & skill weighting")
        preset_names = ["Custom job description"] + list(presets.keys())
        selected_preset = st.selectbox(
            "Select a role preset or enter a custom job description",
            options=preset_names,
            index=1 if len(preset_names) > 1 else 0,
        )

        default_jd = "" if selected_preset == "Custom job description" else presets[selected_preset]["description"]
        job_description = st.text_area(
            "Job description",
            value=default_jd,
            height=175,
            placeholder="Paste required skills, preferred skills, responsibilities, and years of experience...",
        )

        parsed_jd = parse_job_description(job_description, extra_skills=extra_skills)
        custom_weights: Dict[str, float] = dict(parsed_jd.skill_weights)

        if parsed_jd.all_skills:
            with st.expander(
                f"Parsed JD criteria — {parsed_jd.role_title} "
                f"({len(parsed_jd.required_skills)} required, {len(parsed_jd.preferred_skills)} preferred, "
                f"min exp: {parsed_jd.min_years_experience:.1f} yrs)",
                expanded=False,
            ):
                st.caption("Adjust individual skill importance weights (0.5 = nice-to-have, 2.0 = required, 3.0 = critical):")
                cols = st.columns(3)
                for idx, skill in enumerate(parsed_jd.all_skills):
                    default_w = float(parsed_jd.skill_weights.get(skill, 1.0))
                    tag = "Required" if skill in parsed_jd.required_skills else "Preferred"
                    with cols[idx % 3]:
                        custom_weights[skill] = st.slider(
                            f"{skill} ({tag})",
                            min_value=0.5,
                            max_value=3.0,
                            value=default_w,
                            step=0.5,
                            key=f"weight_{selected_preset}_{skill}",
                        )
        elif job_description.strip():
            st.info("No taxonomy skills matched in the JD yet—scoring will rely on full-text similarity, or add custom skills in the sidebar.")

    # ---------------------------
    # STEP 2: CANDIDATE RESUMES INPUT
    # ---------------------------
    candidates: List[Tuple[str, str]] = []
    file_bytes_by_name: Dict[str, bytes] = {}

    with st.container(border=True):
        st.subheader(":material/upload_file: 2. Candidate resumes")
        input_mode = st.segmented_control(
            "Candidate input source",
            options=["Upload resumes (PDF / DOCX / TXT)", "Batch screen CSV dataset", "Paste quick resume"],
            default="Upload resumes (PDF / DOCX / TXT)",
            label_visibility="collapsed",
        )

        if input_mode == "Upload resumes (PDF / DOCX / TXT)":
            col_up, col_sample = st.columns([3, 1])
            with col_up:
                uploaded_files = st.file_uploader(
                    "Upload candidate resumes",
                    type=["pdf", "docx", "txt"],
                    accept_multiple_files=True,
                )
            with col_sample:
                use_samples = st.checkbox(
                    "Load built-in sample resumes",
                    value=not bool(uploaded_files),
                    help="Loads 6 sample PDF resumes + 1 TXT resume from data/sample_resumes/.",
                )

            if uploaded_files:
                for uploaded in uploaded_files:
                    raw_bytes = uploaded.getvalue()
                    text = extract_text(uploaded, filename=uploaded.name)
                    if text.strip():
                        candidates.append((uploaded.name, text))
                        if uploaded.name.lower().endswith(".pdf"):
                            file_bytes_by_name[uploaded.name] = raw_bytes
            elif use_samples and SAMPLE_RESUMES_DIR.exists():
                sample_files = sorted(
                    p for p in SAMPLE_RESUMES_DIR.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}
                )
                for path in sample_files:
                    text = extract_text(path)
                    if text.strip():
                        candidates.append((path.name, text))
                        if path.suffix.lower() == ".pdf":
                            file_bytes_by_name[path.name] = path.read_bytes()
                if candidates:
                    st.caption(f"Loaded {len(candidates)} sample resumes from `data/sample_resumes/`.")

        elif input_mode == "Batch screen CSV dataset":
            col_csv1, col_csv2 = st.columns([2, 1])
            with col_csv1:
                uploaded_csv = st.file_uploader(
                    "Upload resume CSV (columns: Resume or Resume_str, optional ID/Category)",
                    type=["csv"],
                )
            with col_csv2:
                use_builtin_csv = st.checkbox(
                    "Use built-in Resume.csv (96 resumes)",
                    value=uploaded_csv is None,
                )

            csv_df = None
            if uploaded_csv is not None:
                csv_df = pd.read_csv(uploaded_csv)
            elif use_builtin_csv and SAMPLE_CSV_PATH.exists():
                csv_df = pd.read_csv(SAMPLE_CSV_PATH)

            if csv_df is not None:
                text_col = "Resume_str" if "Resume_str" in csv_df.columns else ("Resume" if "Resume" in csv_df.columns else None)
                if text_col is None:
                    st.error("CSV must include a `Resume_str` or `Resume` column.")
                else:
                    if "Category" in csv_df.columns:
                        cats = ["All categories"] + sorted(csv_df["Category"].dropna().unique().tolist())
                        chosen_cat = st.selectbox("Filter dataset by category", cats)
                        if chosen_cat != "All categories":
                            csv_df = csv_df[csv_df["Category"] == chosen_cat]

                    max_rows = st.slider("Max resumes to screen from CSV", 5, min(200, len(csv_df)), min(30, len(csv_df)))
                    subset = csv_df.head(max_rows)
                    for idx, row in subset.iterrows():
                        cid = row["ID"] if "ID" in subset.columns else idx + 1
                        cat = f" [{row['Category']}]" if "Category" in subset.columns else ""
                        candidates.append((f"Candidate-{cid}{cat}", str(row[text_col])))
                    st.caption(f"Queued {len(candidates)} candidates from CSV dataset.")

        else:
            c_name = st.text_input("Candidate name", value="Quick Paste Candidate")
            c_text = st.text_area(
                "Paste resume text",
                height=160,
                placeholder="Paste raw resume text here for instant screening, ATS audit, and interview prep...",
            )
            if c_text.strip():
                candidates.append((c_name.strip() or "Candidate", c_text))

    if not job_description.strip():
        st.warning("Enter or select a job description above to begin screening.")
        return

    if not candidates:
        st.info("Upload resumes, choose the CSV dataset, or paste resume text to view rankings.")
        return

    results, final_jd, engine_used = screen_candidates(
        candidates=candidates,
        job_description=job_description,
        engine=selected_engine,
        custom_skill_weights=custom_weights,
        extra_skills=extra_skills,
        weight_skills=w_skill,
        weight_semantic=w_sem,
        weight_experience=w_exp,
        classifier=classifier,
        blind_mode=blind_mode,
    )

    # ---------------------------
    # TOP KPI SUMMARY STRIP
    # ---------------------------
    strong_count = sum(1 for r in results if r.fit_tier == "Strong Fit")
    avg_score = round(sum(r.final_score for r in results) / len(results), 1)
    avg_ats = round(sum(r.ats_score for r in results) / len(results), 1)
    top = results[0]

    with st.container(horizontal=True):
        st.metric("Candidates screened", len(results), border=True)
        st.metric("Top candidate", top.candidate_name, f"{top.final_score:.1f}% ({top.fit_tier})", border=True)
        st.metric("Strong fit shortlist", strong_count, f"of {len(results)} total", border=True)
        st.metric("Average fit / ATS", f"{avg_score:.1f}%", f"ATS {avg_ats:.0f}/100 · {engine_used}", border=True)

    if blind_mode:
        st.badge("Blind screening active — identities masked", icon=":material/visibility_off:", color="blue")

    rows = [
        {
            "Rank": r.rank,
            "Candidate": r.candidate_name,
            "Status": st.session_state["shortlist_decisions"].get(r.candidate_name, "Pending"),
            "Overall Score (%)": r.final_score,
            "Fit Tier": r.fit_tier,
            "Skill Match (%)": r.skill_score,
            "Similarity (%)": r.semantic_score,
            "Experience Fit (%)": r.experience_score,
            "ATS Score": r.ats_score,
            "Exp (yrs)": r.years_experience,
            "Predicted Role": r.predicted_category,
            "Matched Skills": ", ".join(r.matched_skills),
            "Missing Required": ", ".join(r.missing_required_skills),
        }
        for r in results
    ]
    results_df = pd.DataFrame(rows)

    tab_rank, tab_viz, tab_explain, tab_ats, tab_export = st.tabs([
        ":material/leaderboard: Ranked leaderboard",
        ":material/analytics: Visual comparison",
        ":material/psychology: Explainability & simulator",
        ":material/fact_check: ATS audit & interview prep",
        ":material/download: ML metrics & export",
    ])

    # ---------------------------
    # TAB 1: RANKED LEADERBOARD & KNOCKOUT FILTERS
    # ---------------------------
    with tab_rank:
        f1, f2, f3 = st.columns([2, 1, 2])
        with f1:
            tier_filter = st.pills(
                "Filter by fit tier",
                options=["Strong Fit", "Moderate Fit", "Low Fit"],
                selection_mode="multi",
                default=["Strong Fit", "Moderate Fit", "Low Fit"],
            )
        with f2:
            min_score_cutoff = st.number_input("Minimum score cutoff (%)", min_value=0, max_value=100, value=0, step=5)
        with f3:
            must_have_filter = st.multiselect(
                "Knockout filter (must possess all selected skills)",
                options=final_jd.all_skills,
                default=[],
            )

        filtered_names = set()
        for r in results:
            if tier_filter and r.fit_tier not in tier_filter:
                continue
            if r.final_score < min_score_cutoff:
                continue
            cand_lower = {s.lower() for s in r.candidate_skills}
            if must_have_filter and not all(req.lower() in cand_lower for req in must_have_filter):
                continue
            filtered_names.add(r.candidate_name)

        filtered_df = results_df[results_df["Candidate"].isin(filtered_names)]
        st.dataframe(
            filtered_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Overall Score (%)": st.column_config.ProgressColumn(
                    "Overall Score (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "ATS Score": st.column_config.ProgressColumn(
                    "ATS Score",
                    min_value=0,
                    max_value=100,
                    format="%.0f/100",
                ),
            },
        )

        # Quick Recruiter Shortlist Action Bar
        with st.container(border=True):
            st.markdown("**Recruiter shortlist tracker**")
            d1, d2, d3 = st.columns([2, 1, 1])
            target_cand = d1.selectbox("Candidate", [r.candidate_name for r in results], key="decision_cand")
            target_status = d2.selectbox("Decision", ["Shortlisted", "Phone Screen", "Hold", "Rejected", "Pending"], key="decision_val")
            if d3.button("Save decision", icon=":material/check:", width="stretch"):
                st.session_state["shortlist_decisions"][target_cand] = target_status
                st.rerun()

    # ---------------------------
    # TAB 2: VISUAL COMPARISON (BAR + RADAR + HEATMAP)
    # ---------------------------
    with tab_viz:
        top_n = results[: min(12, len(results))]
        chart_df = pd.DataFrame([
            {
                "Candidate": r.candidate_name,
                "Weighted Skill Match": r.skill_score,
                "Text Similarity": r.semantic_score,
                "Experience Fit": r.experience_score,
                "ATS Readiness": r.ats_score,
                "Overall Score": r.final_score,
                "Fit Tier": r.fit_tier,
            }
            for r in top_n
        ])

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_bar = px.bar(
                chart_df.sort_values("Overall Score", ascending=True),
                x="Overall Score",
                y="Candidate",
                color="Fit Tier",
                orientation="h",
                title="Candidate overall fit ranking",
                color_discrete_map={
                    "Strong Fit": "#10b981",
                    "Moderate Fit": "#f59e0b",
                    "Low Fit": "#ef4444",
                },
                range_x=[0, 105],
            )
            fig_bar.update_layout(height=410, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_bar, width="stretch")

        with col_c2:
            # 5-Axis Candidate Comparison Radar Chart
            radar_candidates = results[: min(3, len(results))]
            axes = ["Skill Match", "Similarity", "Experience Fit", "ATS Readiness", "Impact Signals"]
            fig_radar = go.Figure()
            for r in radar_candidates:
                impact_score = min(100.0, len(r.quantified_impacts) * 25.0)
                vals = [r.skill_score, r.semantic_score, r.experience_score, r.ats_score, impact_score]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=axes + [axes[0]],
                        fill="toself",
                        name=f"#{r.rank} {r.candidate_name}",
                    )
                )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title="Top candidates multi-dimensional radar",
                height=410,
                margin=dict(l=30, r=30, t=50, b=20),
            )
            st.plotly_chart(fig_radar, width="stretch")

        # Skill Coverage Matrix Heatmap
        if final_jd.all_skills:
            matrix_rows = []
            cand_labels = []
            for r in top_n:
                cand_labels.append(f"#{r.rank} {r.candidate_name}")
                cand_matched = {s.lower() for s in r.matched_skills}
                row_vals = [
                    (2 if skill in final_jd.required_skills else 1) if skill.lower() in cand_matched else 0
                    for skill in final_jd.all_skills
                ]
                matrix_rows.append(row_vals)

            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=matrix_rows,
                    x=final_jd.all_skills,
                    y=cand_labels,
                    colorscale=[[0.0, "#fee2e2"], [0.5, "#bae6fd"], [1.0, "#10b981"]],
                    showscale=False,
                    hovertemplate="Candidate: %{y}<br>Skill: %{x}<br>Status (0=Missing, 1=Preferred, 2=Required): %{z}<extra></extra>",
                )
            )
            fig_heat.update_layout(
                title="Skill coverage matrix (Green = required matched, Blue = preferred matched, Red = missing)",
                height=max(300, 44 * len(top_n)),
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_heat, width="stretch")

    # ---------------------------
    # TAB 3: EXPLAINABILITY, WHAT-IF SKILL SIMULATOR & SIDE-BY-SIDE
    # ---------------------------
    with tab_explain:
        st.markdown("### Why candidates ranked where they did")
        for r in results[: min(12, len(results))]:
            tier_color = "green" if r.fit_tier == "Strong Fit" else ("orange" if r.fit_tier == "Moderate Fit" else "red")
            with st.expander(
                f"#{r.rank} {r.candidate_name} — {r.final_score:.1f}% ({r.fit_tier}) · {r.recommendation}",
                expanded=(r.rank == 1),
            ):
                st.markdown(f":{tier_color}-badge[{r.fit_tier}] :blue-badge[ATS {r.ats_score:.0f}/100] :violet-badge[{r.predicted_category}]")
                st.write(r.explanation_summary)

                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown("**Strengths**")
                    for item in r.strengths:
                        st.markdown(f"- {item}")
                    st.markdown("**Matched skills**")
                    st.markdown(format_inline_badges(r.matched_skills, "green"))
                with c_right:
                    st.markdown("**Skill & profile gaps**")
                    if r.gaps:
                        for item in r.gaps:
                            st.markdown(f"- {item}")
                    else:
                        st.markdown("- No skill or experience gaps detected.")
                    st.markdown("**Missing required**")
                    st.markdown(format_inline_badges(r.missing_required_skills, "red"))
                    st.markdown("**Missing preferred**")
                    st.markdown(format_inline_badges(r.missing_preferred_skills, "orange"))

        # Live What-If Upskilling Simulator
        with st.container(border=True):
            st.markdown("### :material/science: What-if skill simulator")
            st.caption("Simulate how acquiring missing JD skills changes a candidate's weighted score and hiring tier.")
            sim_cand_name = st.selectbox("Select candidate to simulate", [r.candidate_name for r in results], key="sim_cand")
            sim_cand = next(r for r in results if r.candidate_name == sim_cand_name)

            if sim_cand.missing_skills:
                added_skills = st.pills(
                    "Simulate adding missing skills",
                    options=sim_cand.missing_skills,
                    selection_mode="multi",
                )
                simulated_skill_set = list(set(sim_cand.candidate_skills) | set(added_skills or []))
                new_skill_pct, _, _ = compute_weighted_skill_score(simulated_skill_set, final_jd.skill_weights)
                total_w = max(1e-6, w_skill + w_sem + w_exp)
                new_final = round(
                    ((w_skill * new_skill_pct) + (w_sem * sim_cand.semantic_score) + (w_exp * sim_cand.experience_score))
                    / total_w,
                    2,
                )
                new_tier, new_rec = classify_fit_tier(new_final)
                delta = round(new_final - sim_cand.final_score, 2)
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Current score", f"{sim_cand.final_score:.1f}%", sim_cand.fit_tier)
                sc2.metric("Simulated score", f"{new_final:.1f}%", f"+{delta:.1f}%" if delta > 0 else "No change")
                sc3.metric("Simulated fit tier", new_tier, new_rec)
            else:
                st.success(f"{sim_cand.candidate_name} already matches 100% of the parsed JD skills!")

        if len(results) >= 2:
            with st.container(border=True):
                st.markdown("### :material/compare: Side-by-side candidate comparison")
                names_list = [r.candidate_name for r in results]
                ca, cb = st.columns(2)
                cand_a_name = ca.selectbox("Candidate A", names_list, index=0, key="cmp_a")
                cand_b_name = cb.selectbox("Candidate B", names_list, index=min(1, len(names_list) - 1), key="cmp_b")
                cand_a = next(r for r in results if r.candidate_name == cand_a_name)
                cand_b = next(r for r in results if r.candidate_name == cand_b_name)
                comp_df = pd.DataFrame({
                    "Metric": [
                        "Rank",
                        "Overall Score (%)",
                        "Fit Tier",
                        "ATS Readiness",
                        "Skill Match (%)",
                        "Similarity (%)",
                        "Experience Fit (%)",
                        "Experience (yrs)",
                        "Education",
                        "Quantified Impacts",
                        "Matched Skills",
                        "Missing Required",
                    ],
                    cand_a.candidate_name: [
                        cand_a.rank,
                        cand_a.final_score,
                        cand_a.fit_tier,
                        f"{cand_a.ats_score:.0f}/100",
                        cand_a.skill_score,
                        cand_a.semantic_score,
                        cand_a.experience_score,
                        cand_a.years_experience,
                        cand_a.education_level,
                        ", ".join(cand_a.quantified_impacts) or "None",
                        ", ".join(cand_a.matched_skills) or "None",
                        ", ".join(cand_a.missing_required_skills) or "None",
                    ],
                    cand_b.candidate_name: [
                        cand_b.rank,
                        cand_b.final_score,
                        cand_b.fit_tier,
                        f"{cand_b.ats_score:.0f}/100",
                        cand_b.skill_score,
                        cand_b.semantic_score,
                        cand_b.experience_score,
                        cand_b.years_experience,
                        cand_b.education_level,
                        ", ".join(cand_b.quantified_impacts) or "None",
                        ", ".join(cand_b.matched_skills) or "None",
                        ", ".join(cand_b.missing_required_skills) or "None",
                    ],
                })
                st.table(comp_df)

    # ---------------------------
    # TAB 4: ATS AUDIT, INTERVIEW PREP & RESUME PREVIEW
    # ---------------------------
    with tab_ats:
        inspected_name = st.selectbox(
            "Select candidate for ATS readiness audit, interview prep & document preview",
            [r.candidate_name for r in results],
            key="ats_cand",
        )
        inspected = next(r for r in results if r.candidate_name == inspected_name)

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("ATS readiness", f"{inspected.ats_score:.0f}/100")
        a2.metric("Quantified metrics", len(inspected.quantified_impacts))
        a3.metric("Strong action verbs", len(inspected.action_verbs_used))
        a4.metric("Detected experience", f"{inspected.years_experience:.1f} yrs", inspected.education_level)

        col_audit, col_interview = st.columns(2)
        with col_audit:
            with st.container(border=True):
                st.markdown("#### :material/fact_check: ATS quality & impact signals")
                st.markdown("**Quantified impact metrics found:**")
                st.markdown(format_inline_badges(inspected.quantified_impacts, "blue"))
                st.markdown("**Action verbs detected:**")
                st.markdown(format_inline_badges(inspected.action_verbs_used, "violet"))
                st.markdown("**ATS improvement recommendations:**")
                if inspected.ats_tips:
                    for tip in inspected.ats_tips:
                        st.markdown(f"- {tip}")
                else:
                    st.success("Strong ATS formatting, impact quantification, and section completeness.")

        with col_interview:
            with st.container(border=True):
                st.markdown("#### :material/quiz: Tailored interview questions")
                for section, q_list in inspected.interview_questions.items():
                    if q_list:
                        st.markdown(f"**{section}**")
                        for q in q_list:
                            st.markdown(f"- {q}")

        with st.expander(":material/description: Inspect resume text / PDF preview"):
            pdf_rendered = False
            if not blind_mode and inspected.original_name in file_bytes_by_name and hasattr(st, "pdf"):
                try:
                    import streamlit_pdf  # noqa: F401

                    st.pdf(file_bytes_by_name[inspected.original_name], height=480)
                    pdf_rendered = True
                except Exception:
                    pdf_rendered = False

            if not pdf_rendered:
                st.text_area(
                    "Extracted resume content",
                    value=inspected.raw_preview,
                    height=260,
                    disabled=True,
                )
                if not blind_mode and inspected.original_name in file_bytes_by_name:
                    st.download_button(
                        "Download original PDF resume",
                        data=file_bytes_by_name[inspected.original_name],
                        file_name=inspected.original_name,
                        mime="application/pdf",
                        icon=":material/picture_as_pdf:",
                    )

    # ---------------------------
    # TAB 5: ML MODEL METRICS & EXPORT
    # ---------------------------
    with tab_export:
        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download ranked candidates (CSV)",
                data=csv_bytes,
                file_name="ranked_candidates.csv",
                mime="text/csv",
                icon=":material/table_view:",
                width="stretch",
            )
        with ex2:
            report_md = build_markdown_report(
                results, final_jd, engine_used, st.session_state["shortlist_decisions"]
            )
            st.download_button(
                "Download hiring packet (Markdown)",
                data=report_md.encode("utf-8"),
                file_name="hiring_packet.md",
                mime="text/markdown",
                icon=":material/article:",
                width="stretch",
            )
        with ex3:
            json_packet = json.dumps(
                [
                    {
                        "rank": r.rank,
                        "candidate_name": r.candidate_name,
                        "decision": st.session_state["shortlist_decisions"].get(r.candidate_name, "Pending"),
                        "final_score": r.final_score,
                        "fit_tier": r.fit_tier,
                        "ats_score": r.ats_score,
                        "matched_skills": r.matched_skills,
                        "missing_required_skills": r.missing_required_skills,
                        "interview_questions": r.interview_questions,
                    }
                    for r in results
                ],
                indent=2,
            ).encode("utf-8")
            st.download_button(
                "Download structured results (JSON)",
                data=json_packet,
                file_name="screening_results.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
            )

        if EVAL_METRICS_PATH.exists():
            st.markdown("### Offline ML classifier & ranking benchmark")
            eval_data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            cm_metrics = eval_data.get("classifier_metrics", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test accuracy", f"{cm_metrics.get('test_accuracy', 0) * 100:.1f}%", border=True)
            m2.metric("Macro precision", f"{cm_metrics.get('test_precision_macro', 0) * 100:.1f}%", border=True)
            m3.metric("Macro recall", f"{cm_metrics.get('test_recall_macro', 0) * 100:.1f}%", border=True)
            m4.metric("5-fold CV macro F1", f"{cm_metrics.get('cv_f1_macro_mean', 0) * 100:.1f}%", border=True)

            img_c1, img_c2 = st.columns(2)
            if CONFUSION_MATRIX_PATH.exists():
                img_c1.image(
                    Image.open(CONFUSION_MATRIX_PATH),
                    caption="Resume category classifier confusion matrix (test split)",
                    alt="Confusion matrix heatmap for resume category classifier",
                    width="stretch",
                )
            if CATEGORY_DIST_PATH.exists():
                img_c2.image(
                    Image.open(CATEGORY_DIST_PATH),
                    caption="Resume dataset distribution by category",
                    alt="Bar chart showing number of resumes per job category",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
