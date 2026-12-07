"""mRNA-VIP — Clinical Safety & Dosage Intelligence Platform (Streamlit UI).

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from attention import (DEFAULT_SEQUENCE, InvalidSequenceError, multi_head_attention,  # noqa: E402
                       plot_attention, run_attention, encode_sequence, positional_encoding)
from config import (CHROMA_DIR, DISCLAIMER, FIGURES_DIR, LATENCY_LOG_PATH, METRICS_PATH,  # noqa: E402
                    MODEL_PATH, RAW_DATA_PATH, REACTION_LEVELS, TEST_PREDICTIONS_PATH)
from data_pipeline import MissingColumnError, clean, load_and_validate, profile  # noqa: E402
from guideline_rules import (DEFAULT_BIOMARKER_ULN, STATUS_CONTRA, STATUS_DEFER,  # noqa: E402
                             STATUS_ELIGIBLE, STATUS_REVIEW, evaluate)
from rag_index import GuidelineIndex, build_index, retrieve_for_patient  # noqa: E402
from report_generator import DEFAULT_MODELS, ReportGenerationError, generate_report, save_report, to_markdown  # noqa: E402
from risk_model import FEATURES, MODEL_LABELS, dose_response, load_metrics, load_model  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="mRNA-VIP · Clinical Safety Intelligence", page_icon="🧬", layout="wide")

TEAL, NAVY, AMBER, RED, GREY = "#0F6E6E", "#1F3A5F", "#C98A1B", "#B23A3A", "#8A8A8A"
STATUS_COLORS = {STATUS_ELIGIBLE: TEAL, STATUS_REVIEW: AMBER, STATUS_DEFER: NAVY,
                 STATUS_CONTRA: RED, "INSUFFICIENT GUIDELINE CONTEXT": GREY}
STATUS_ICON = {STATUS_ELIGIBLE: "✅", STATUS_REVIEW: "⚠️", STATUS_DEFER: "⏸️", STATUS_CONTRA: "⛔"}

st.markdown("""<style>
.block-container{padding-top:1.6rem}
.disclaimer{background:#FFF6E5;border-left:4px solid #C98A1B;padding:.6rem .9rem;border-radius:4px;font-size:.88rem}
.status{padding:.9rem 1.1rem;border-radius:8px;color:white;font-weight:600;font-size:1.15rem}
.cite{background:#F2F6F8;border-left:3px solid #0F6E6E;padding:.45rem .8rem;margin:.35rem 0;font-size:.88rem;border-radius:3px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ bootstrap
def artifacts_ready() -> bool:
    return all(p.exists() for p in [MODEL_PATH, METRICS_PATH, TEST_PREDICTIONS_PATH,
                                     CHROMA_DIR / "embedder.joblib"])


@st.cache_resource(show_spinner="Running the full pipeline (first launch only)…")
def bootstrap(embed_backend: str):
    from pipeline import run_all
    if not artifacts_ready():
        run_all(embed_backend, verbose=False)
    return True


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_index():
    return GuidelineIndex()


@st.cache_data
def get_raw_data() -> pd.DataFrame:
    return load_and_validate(RAW_DATA_PATH)


@st.cache_data
def get_metrics() -> dict:
    return load_metrics()


def clear_caches():
    st.cache_resource.clear()
    st.cache_data.clear()


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🧬 mRNA-VIP")
    st.caption("Vaccine Clinical Safety & Dosage Intelligence")
    st.divider()
    st.markdown("**Report generator**")
    backend_label = st.radio("Backend", ["Offline rules engine", "Anthropic (Claude)", "OpenAI"],
                             help="The offline engine needs no API key. LLM backends are validated "
                                  "against the Pydantic schema and the same guardrails.")
    backend = {"Offline rules engine": "offline", "Anthropic (Claude)": "anthropic", "OpenAI": "openai"}[backend_label]
    llm_model, api_key = None, None
    if backend != "offline":
        env_var = "ANTHROPIC_API_KEY" if backend == "anthropic" else "OPENAI_API_KEY"
        llm_model = st.text_input("Model", DEFAULT_MODELS[backend])
        api_key = st.text_input(f"API key ({env_var})", value=os.getenv(env_var, ""), type="password")
    st.divider()
    st.markdown("**Clinical thresholds**")
    biomarker_uln = st.number_input(
        "Biomarker reference limit (mg/L)", 1.0, 30.0, DEFAULT_BIOMARKER_ULN, 0.5,
        help="The guideline says 'meaningfully above the normal reference range' without a number. "
             "10 mg/L is a configurable project assumption.")
    k_chunks = st.slider("RAG chunks per query (k)", 1, 3, 3)
    st.divider()
    st.markdown("**Retrieval index**")
    embed_backend = st.selectbox("Embedding backend", ["auto", "tfidf", "sentence-transformers"],
                                 help="auto = all-MiniLM-L6-v2 if available, else offline TF-IDF/LSA")
    if st.button("🔁 Rebuild full pipeline", width="stretch"):
        from pipeline import run_all
        with st.spinner("Retraining models, rebuilding index, regenerating dashboard…"):
            run_all(embed_backend, verbose=False)
        clear_caches()
        st.success("Pipeline rebuilt.")
    st.divider()
    st.markdown(f"<div class='disclaimer'>⚠️ {DISCLAIMER}</div>", unsafe_allow_html=True)

bootstrap(embed_backend)
model = get_model()
index = get_index()
raw = get_raw_data()
data, fill_values = clean(raw)
metrics = get_metrics()
best = metrics["selected_model"]

st.title("mRNA Vaccine Clinical Safety & Dosage Intelligence Platform")
st.caption("ML risk prediction · self-attention on mRNA sequences · RAG over safety guidelines · "
           "schema-validated safety reports")

tabs = st.tabs(["🩺 Patient Assessment", "📋 Batch Screening", "📊 Data Explorer", "🤖 Risk Model",
                "🧬 Attention Engine", "📚 Guideline RAG", "📈 Dashboard", "ℹ️ About"])


def status_banner(status: str, text: str):
    st.markdown(f"<div class='status' style='background:{STATUS_COLORS.get(status, GREY)}'>"
                f"{STATUS_ICON.get(status, 'ℹ️')} {status} — {text}</div>", unsafe_allow_html=True)


def risk_gauge(prob: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%"},
        title={"text": "Predicted high-reaction risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
               "steps": [{"range": [0, 50], "color": "#DCEFEA"}, {"range": [50, 100], "color": "#F6E3D3"}],
               "threshold": {"line": {"color": RED, "width": 3}, "value": 50}}))
    fig.update_layout(height=240, margin=dict(l=35, r=40, t=50, b=0))
    return fig


def dose_chart(patient: dict, recommended_mcg: float):
    dr = dose_response(model, patient)
    fig = go.Figure()
    for x0, x1, color, label in [(25, 50, "#DCEFEA", "Lower-reactogenicity 25–50"),
                                 (50, 100, "#EAF0F7", "Standard 50–100"),
                                 (100, 150, "#F8E1E1", "High-reactogenicity >100 (review)")]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.8, line_width=0, layer="below",
                      annotation_text=label, annotation_position="top left", annotation_font_size=10)
    fig.add_trace(go.Scatter(x=dr.dose_mcg, y=dr.risk_probability * 100, mode="lines",
                             line=dict(color=NAVY, width=3), name="Model risk"))
    cand = float(patient["Vaccine_Dose_mcg"])
    for x, name, color, pos in [(cand, "Candidate", RED, "top center"),
                                (recommended_mcg, "Recommended", TEAL, "bottom center")]:
        if x > 0:
            y = float(dose_response(model, patient, [x]).risk_probability[0]) * 100
            fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[f"{name} {x:g}"],
                                     textposition=pos, marker=dict(size=13, color=color, line=dict(color="white", width=2)),
                                     name=name))
    fig.add_hline(y=50, line_dash="dot", line_color=GREY)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      xaxis_title="Dose (mcg)", yaxis_title="Predicted high-reaction risk (%)",
                      yaxis_range=[0, 100], xaxis_range=[25, 150], plot_bgcolor="white", title="Dose–risk curve for this patient (model what-if)")
    return fig


# ======================================================= TAB 1: Patient assessment
with tabs[0]:
    mode = st.radio("Patient source", ["Existing record", "New patient"], horizontal=True)
    if mode == "Existing record":
        c1, c2 = st.columns([1, 3])
        pid = c1.selectbox("Patient ID", data.Patient_ID.tolist(), index=5)
        row = data[data.Patient_ID == pid].iloc[0].to_dict()
        raw_row = raw[raw.Patient_ID == pid].iloc[0]
        imputed = [c for c in ["Biomarker_Level", "Prior_Reaction_History"] if pd.isna(raw_row[c])]
        c2.markdown("&nbsp;")
        if imputed:
            c2.info(f"Imputed fields for this record: {', '.join(imputed)}")
        c2.caption(f"Recorded outcome in dataset: Reaction_Score = {int(row['Reaction_Score'])}")
        patient = {**row, "Known_Anaphylaxis": False, "Unresolved_Severe_Reaction": False}
    else:
        with st.form("new_patient"):
            a, b, c = st.columns(3)
            age = a.number_input("Age (years)", 1, 100, 58)
            bio = b.number_input("Biomarker level (mg/L)", 0.0, 40.0, 6.2, 0.1)
            cond = c.number_input("Pre-existing conditions", 0, 10, 2)
            dose = a.number_input("Candidate dose (mcg)", 10.0, 200.0, 120.0, 0.5)
            hist = b.selectbox("Prior reaction history", REACTION_LEVELS)
            ana = c.checkbox("Known anaphylaxis to prior dose / component")
            unres = c.checkbox("Active unresolved severe reaction")
            st.form_submit_button("Assess patient", type="primary")
        patient = {"Patient_ID": "NEW", "Age": age, "Biomarker_Level": bio, "Pre_Existing_Conditions": cond,
                   "Vaccine_Dose_mcg": dose, "Prior_Reaction_History": hist,
                   "Known_Anaphylaxis": ana, "Unresolved_Severe_Reaction": unres}
        if not 18 <= age <= 85:
            st.warning("Age is outside the model's training range (18–85); the risk prediction is an extrapolation.")

    prob = float(model.predict_proba(pd.DataFrame([{f: patient[f] for f in FEATURES}]))[0, 1])
    label = "High" if prob >= 0.5 else "Low"
    pre = evaluate(patient, label, prob, None, biomarker_uln)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Age", f"{patient['Age']:g}")
    m2.metric("Biomarker", f"{float(patient['Biomarker_Level']):.2f} mg/L",
              "above limit" if float(patient["Biomarker_Level"]) > biomarker_uln else "within limit",
              delta_color="inverse" if float(patient["Biomarker_Level"]) > biomarker_uln else "off")
    m3.metric("Conditions", int(patient["Pre_Existing_Conditions"]))
    m4.metric("Prior reaction", patient["Prior_Reaction_History"])
    m5.metric("Candidate dose", f"{float(patient['Vaccine_Dose_mcg']):g} mcg")

    g1, g2 = st.columns([1, 2])
    with g1:
        st.plotly_chart(risk_gauge(prob), width="stretch")
        st.markdown(f"**Risk band:** {label} · model: {MODEL_LABELS[best]}")
        status_banner(pre.status, f"{pre.recommended_dose_mcg:g} mcg")
        if pre.flags:
            st.markdown("**Flags**\n" + "\n".join(f"- {f}" for f in pre.flags))
    with g2:
        st.plotly_chart(dose_chart(patient, pre.recommended_dose_mcg), width="stretch")

    st.divider()
    st.subheader("Generate clinical safety report")
    st.caption("Retrieves guideline excerpts for this profile (RAG), generates a report with the selected "
               "backend, validates it against the schema (one retry on failure) and applies dose/eligibility guardrails.")
    if st.button("📝 Generate report", type="primary"):
        if backend != "offline" and not api_key:
            st.error("Enter an API key in the sidebar, or switch to the offline rules engine.")
        else:
            with st.spinner("Retrieving guidelines and generating report…"):
                elevated = float(patient["Biomarker_Level"]) > biomarker_uln
                hits, rag_t, qlog = retrieve_for_patient(patient, elevated, k=k_chunks, index=index)
                chunks = [h["text"] for h in hits]
                try:
                    res = generate_report(patient, label, prob, chunks, backend=backend, model=llm_model,
                                          api_key=api_key, biomarker_uln=biomarker_uln)
                    jpath, mpath = save_report(res, patient, label, prob)
                    st.session_state["last_report"] = dict(res=res, hits=hits, rag_t=rag_t, qlog=qlog,
                                                           jpath=jpath, mpath=mpath, patient=patient,
                                                           label=label, prob=prob)
                except ReportGenerationError as e:
                    st.error(f"Report generation failed after one retry: {e}")
                except Exception as e:  # network / auth errors from the LLM SDKs
                    st.error(f"LLM call failed: {e}")

    lr = st.session_state.get("last_report")
    if lr and lr["patient"].get("Patient_ID") == patient.get("Patient_ID"):
        res, rep = lr["res"], lr["res"].report
        st.markdown(f"<div class='disclaimer'>⚠️ <b>DISCLAIMER:</b> {rep.Disclaimer}</div>", unsafe_allow_html=True)
        st.write("")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Eligible for vaccine", "YES" if rep.Eligible_For_Vaccine else "NO")
        r2.metric("Recommended dose", f"{rep.Recommended_Dose_mg:g} mg", f"{rep.Recommended_Dose_mg*1000:g} mcg",
                  delta_color="off")
        r3.metric("Observation", f"≥ {res.rules.monitoring_minutes} min")
        r4.metric("Latency", f"{lr['rag_t']*1000:.0f} ms RAG", f"{res.latency_s:.2f}s report", delta_color="off")
        st.caption(f"Backend: {res.backend} ({res.model}) · attempts: {res.attempts} · "
                   f"saved: outputs/reports/{lr['jpath'].name} + .md")
        if res.guardrail_notes:
            for n in res.guardrail_notes:
                st.warning(f"🛡️ Guardrail: {n}")
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("#### Reasoning steps")
            for i, s in enumerate(rep.Reasoning_Steps, 1):
                st.markdown(f"{i}. {s}")
        with right:
            st.markdown("#### Guideline excerpts cited")
            for c in rep.FDA_Safety_Warnings_Cited:
                st.markdown(f"<div class='cite'>{c}</div>", unsafe_allow_html=True)
        with st.expander(f"Retrieved chunks ({len(lr['hits'])}) and retrieval queries"):
            st.dataframe(pd.DataFrame(lr["qlog"]).assign(latency_ms=lambda d: (d.latency_s * 1000).round(2))
                         .drop(columns="latency_s"), width="stretch", hide_index=True)
            for h in lr["hits"]:
                st.markdown(f"**Chunk {h['chunk_index']}** · {h['section']} · similarity {h['similarity']:.3f}")
                st.text(h["text"])
        if res.backend != "offline":
            with st.expander("Prompt sent to the LLM and raw responses"):
                st.code(res.system_prompt, language="text")
                st.code(res.user_prompt, language="text")
                for i, r in enumerate(res.raw_responses, 1):
                    st.markdown(f"Attempt {i}")
                    st.code(r, language="json")
        with st.expander("Validated JSON (ClinicalSafetyReport)"):
            st.code(rep.model_dump_json(indent=2), language="json")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Report JSON", rep.model_dump_json(indent=2), lr["jpath"].name, "application/json")
        d2.download_button("⬇️ Report Markdown", to_markdown(res, lr["patient"], lr["label"], lr["prob"]),
                           lr["mpath"].name, "text/markdown")


# ======================================================= TAB 2: Batch screening
@st.cache_data
def screen(df: pd.DataFrame, uln: float) -> pd.DataFrame:
    probs = model.predict_proba(df[FEATURES])[:, 1]
    out = []
    for (_, r), p in zip(df.iterrows(), probs):
        lab = "High" if p >= 0.5 else "Low"
        o = evaluate(r.to_dict(), lab, float(p), None, uln)
        out.append({"Patient_ID": r.Patient_ID, "Age": r.Age, "Biomarker_Level": r.Biomarker_Level,
                    "Conditions": r.Pre_Existing_Conditions, "Prior_Reaction": r.Prior_Reaction_History,
                    "Candidate_Dose_mcg": r.Vaccine_Dose_mcg, "Risk_Probability": round(float(p), 3),
                    "Risk_Band": lab, "Status": o.status, "Recommended_Dose_mcg": o.recommended_dose_mcg,
                    "Dose_Change_mcg": round(o.recommended_dose_mcg - r.Vaccine_Dose_mcg, 1),
                    "Monitoring_min": o.monitoring_minutes, "Flags": "; ".join(o.flags),
                    "Actual_Reaction_Score": r.get("Reaction_Score", np.nan)})
    return pd.DataFrame(out)

with tabs[1]:
    src = st.session_state.get("uploaded_clean")
    st.caption("Source: " + ("uploaded file" if src is not None else "patient_records.csv") +
               " · rules applied against the full guideline document")
    sc = screen(src if src is not None else data, biomarker_uln)
    counts = sc.Status.value_counts()
    cols = st.columns(len(STATUS_COLORS) - 1)
    for col, s in zip(cols, [STATUS_ELIGIBLE, STATUS_REVIEW, STATUS_DEFER, STATUS_CONTRA]):
        col.metric(f"{STATUS_ICON[s]} {s.title()}", int(counts.get(s, 0)))
    a, b = st.columns(2)
    fig = px.histogram(sc, x="Risk_Probability", color="Status", nbins=30, color_discrete_map=STATUS_COLORS,
                       title="Predicted risk distribution by guideline status")
    fig.update_layout(height=340, bargap=0.05, margin=dict(t=50, b=10))
    a.plotly_chart(fig, width="stretch")
    fig2 = px.scatter(sc, x="Candidate_Dose_mcg", y="Recommended_Dose_mcg", color="Status",
                      color_discrete_map=STATUS_COLORS, hover_data=["Patient_ID", "Risk_Probability"],
                      title="Candidate vs recommended dose")
    fig2.add_shape(type="line", x0=25, y0=25, x1=150, y1=150, line=dict(dash="dot", color=GREY))
    fig2.update_layout(height=340, margin=dict(t=50, b=10))
    b.plotly_chart(fig2, width="stretch")
    f1, f2, f3 = st.columns(3)
    sel = f1.multiselect("Status", sorted(sc.Status.unique()), default=sorted(sc.Status.unique()))
    band = f2.multiselect("Risk band", ["High", "Low"], default=["High", "Low"])
    only_changed = f3.checkbox("Only patients whose dose changes")
    view = sc[sc.Status.isin(sel) & sc.Risk_Band.isin(band)]
    if only_changed:
        view = view[view.Dose_Change_mcg != 0]
    st.dataframe(view, width="stretch", hide_index=True, height=380,
                 column_config={"Risk_Probability": st.column_config.ProgressColumn(
                     "Risk", min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇️ Download screening results (CSV)", view.to_csv(index=False),
                       "screening_results.csv", "text/csv")


# ======================================================= TAB 3: Data explorer
with tabs[2]:
    up = st.file_uploader("Validate / screen your own CSV (same 7 columns)", type="csv")
    if up is not None:
        try:
            udf = load_and_validate(up)
            ucl, _ = clean(udf)
            st.session_state["uploaded_clean"] = ucl
            st.success(f"Valid file: {len(udf)} rows. Batch Screening now uses it.")
        except MissingColumnError as e:
            st.error(f"❌ {e}")
        except ValueError as e:
            st.error(f"❌ {e}")
    elif "uploaded_clean" in st.session_state:
        del st.session_state["uploaded_clean"]

    prof = profile(raw)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", prof["shape"][0])
    c2.metric("Columns", prof["shape"][1])
    c3.metric("Missing biomarker", f"{prof['missing']['Biomarker_Level']} ({prof['missing_pct']['Biomarker_Level']}%)")
    c4.metric("Missing reaction history", f"{prof['missing']['Prior_Reaction_History']} "
                                          f"({prof['missing_pct']['Prior_Reaction_History']}%)")
    st.info(f"Imputation: Biomarker_Level → median ({fill_values['Biomarker_Level']:.2f}); "
            f"Prior_Reaction_History → mode ('{fill_values['Prior_Reaction_History']}'). "
            "Note: the CSV is read so that the literal value 'None' is a category, not a missing value.")
    a, b, c = st.columns(3)
    bal = data.Reaction_Score.map({0: "Low (0)", 1: "High (1)"}).value_counts().reset_index()
    a.plotly_chart(px.pie(bal, names="Reaction_Score", values="count", hole=.5, title="Class balance",
                          color_discrete_sequence=[TEAL, AMBER]).update_layout(height=320), width="stretch")
    feat = b.selectbox("Distribution of", ["Biomarker_Level", "Age", "Vaccine_Dose_mcg"])
    b.plotly_chart(px.histogram(data, x=feat, color=data.Reaction_Score.astype(str), barmode="overlay",
                                nbins=30, color_discrete_map={"0": TEAL, "1": AMBER},
                                title=f"{feat} by Reaction_Score").update_layout(height=320, legend_title=""),
                   width="stretch")
    num = data.assign(History=data.Prior_Reaction_History.map({k: i for i, k in enumerate(REACTION_LEVELS)}))
    corr = num[["Age", "Biomarker_Level", "Pre_Existing_Conditions", "Vaccine_Dose_mcg", "History",
                "Reaction_Score"]].corr().round(2)
    c.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                             title="Correlation").update_layout(height=320), width="stretch")
    a, b = st.columns(2)
    rate = data.groupby("Pre_Existing_Conditions").Reaction_Score.mean().reset_index()
    a.plotly_chart(px.bar(rate, x="Pre_Existing_Conditions", y="Reaction_Score", color_discrete_sequence=[NAVY],
                          title="High-reaction rate by pre-existing conditions").update_layout(height=300,
                          yaxis_tickformat=".0%"), width="stretch")
    rate2 = data.groupby("Prior_Reaction_History").Reaction_Score.mean().reindex(REACTION_LEVELS).reset_index()
    b.plotly_chart(px.bar(rate2, x="Prior_Reaction_History", y="Reaction_Score", color_discrete_sequence=[NAVY],
                          title="High-reaction rate by prior reaction").update_layout(height=300,
                          yaxis_tickformat=".0%"), width="stretch")
    with st.expander("Summary statistics & cleaned data"):
        st.dataframe(prof["describe"], width="stretch")
        st.dataframe(data, width="stretch", hide_index=True, height=300)


# ======================================================= TAB 4: Risk model
with tabs[3]:
    rows = [{"Model": v["label"] + (" ✅ selected" if k == best else ""), "Test F1": v["f1"],
             "Accuracy": v["accuracy"], "ROC AUC": v["roc_auc"],
             "5-fold CV F1": f"{v['cv_f1_mean']:.3f} ± {v['cv_f1_std']:.3f}"}
            for k, v in metrics["models"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption(f"80/20 stratified split, seed 42 · train n={metrics['n_train']}, test n={metrics['n_test']} · "
               "selection by held-out F1 (FR-1.7) · Age, Biomarker_Level, Vaccine_Dose_mcg standardised; "
               "Prior_Reaction_History ordinal-encoded (None<Mild<Moderate).")
    preds = pd.read_csv(TEST_PREDICTIONS_PATH)
    a, b, c = st.columns(3)
    from sklearn.metrics import roc_curve
    rf = go.Figure()
    for k, color in [("logistic_regression", TEAL), ("random_forest", AMBER)]:
        fpr, tpr, _ = roc_curve(preds.y_true, preds[f"{k}_score"])
        rf.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{MODEL_LABELS[k]} ({metrics['models'][k]['roc_auc']:.2f})",
                                line=dict(color=color, width=3 if k == best else 1.5)))
    rf.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color=GREY))
    rf.update_layout(title="ROC curve", height=360, xaxis_title="FPR", yaxis_title="TPR",
                     legend=dict(x=.35, y=.05), margin=dict(t=50))
    a.plotly_chart(rf, width="stretch")
    which = b.selectbox("Confusion matrix for", list(metrics["models"]), format_func=MODEL_LABELS.get,
                        index=list(metrics["models"]).index(best))
    cm = np.array(metrics["models"][which]["confusion_matrix"])
    b.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred Low", "Pred High"], y=["Actual Low", "Actual High"],
                             color_continuous_scale="Blues").update_layout(height=320, coloraxis_showscale=False,
                             margin=dict(t=20)), width="stretch")
    fi = pd.Series(metrics["models"][which]["feature_importance"]).sort_values()
    c.plotly_chart(px.bar(fi, orientation="h", color_discrete_sequence=[NAVY],
                          title="Coefficients" if which == "logistic_regression" else "Feature importance")
                   .update_layout(height=360, showlegend=False, yaxis_title="", xaxis_title=""),
                   width="stretch")
    rep = pd.DataFrame(metrics["models"][which]["classification_report"]).T.round(3)
    st.markdown(f"**Classification report — {MODEL_LABELS[which]}**")
    st.dataframe(rep, width="stretch")
    lr_, rf_ = metrics["models"]["logistic_regression"], metrics["models"]["random_forest"]
    st.markdown(
        f"**Comparison.** Logistic Regression reaches F1 {lr_['f1']:.3f} / AUC {lr_['roc_auc']:.3f} against "
        f"Random Forest's {rf_['f1']:.3f} / {rf_['roc_auc']:.3f}. The risk signal in this data is close to "
        "monotonic and additive (risk climbs steadily with biomarker, conditions, dose and age), which a linear "
        "model captures with few parameters, while the forest's extra flexibility mostly fits noise on 400 "
        "training rows. The selected model is the one with the higher held-out F1.")


# ======================================================= TAB 5: Attention engine
with tabs[4]:
    st.markdown(r"$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ — "
                "implemented from scratch in NumPy.")
    a, b, c, d = st.columns([3, 1, 1, 1])
    seq_in = a.text_input("mRNA sequence (A, C, G, U · 5–50 nt)", DEFAULT_SEQUENCE)
    seed = b.number_input("Weight seed", 0, 999, 7)
    use_pos = c.checkbox("Positional encoding", True)
    heads = d.selectbox("Heads", [1, 2, 4], index=0)
    try:
        seq, attn, out, det = run_attention(seq_in, use_positional=use_pos, seed=int(seed))
        X = encode_sequence(seq) + (positional_encoding(len(seq), 8) if use_pos else 0)
        labels = [f"{x}{i+1}" for i, x in enumerate(seq)]
        if heads == 1:
            fig = px.imshow(attn, x=labels, y=labels, color_continuous_scale="Viridis",
                            labels=dict(x="Key (attended to)", y="Query", color="Weight"))
            fig.update_layout(height=560, title="Self-attention weights")
            st.plotly_chart(fig, width="stretch")
        else:
            hw, cat = multi_head_attention(X, n_heads=heads, d_k=8 // heads, seed=int(seed))
            cols = st.columns(heads)
            for h, col in enumerate(cols):
                col.plotly_chart(px.imshow(hw[h], x=labels, y=labels, color_continuous_scale="Viridis")
                                 .update_layout(height=380, title=f"Head {h+1}", coloraxis_showscale=False),
                                 width="stretch")
            st.caption(f"Concatenated multi-head output shape: {cat.shape}")
        rs = attn.sum(axis=1)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Matrix shape", f"{attn.shape[0]}×{attn.shape[1]}")
        k2.metric("Row sums ≈ 1", "✅" if np.allclose(rs, 1) else "❌", f"max |err| {np.abs(rs-1).max():.1e}",
                  delta_color="off")
        top = np.unravel_index(np.argmax(attn - np.eye(len(seq)) * attn), attn.shape)
        k3.metric("Strongest off-diagonal link", f"{labels[top[0]]} → {labels[top[1]]}", f"{attn[top]:.3f}",
                  delta_color="off")
        recv = attn.sum(axis=0)
        k4.metric("Most attended-to base", labels[int(recv.argmax())], f"{recv.max():.2f} total", delta_color="off")
        by_base = pd.DataFrame(attn, index=list(seq), columns=list(seq)).groupby(level=0).mean().T.groupby(level=0).mean().T
        with st.expander("Base-to-base average attention, Q/K/V and interpretation"):
            st.dataframe(by_base.round(3), width="stretch")
            st.markdown(
                "Each row is one query position; its weights form a probability distribution over all key "
                "positions. Because the embeddings and projections are random (untrained), the pattern "
                "reflects geometry rather than biology: a key whose projected vector aligns with many queries "
                "becomes a column 'hub' that most rows attend to. Identical bases share an embedding, so "
                "without positional encoding all copies of a base produce identical rows; switching positional "
                "encoding on breaks that symmetry. Training on a real objective is what would make these "
                "weights biologically meaningful.")
            st.code(f"Q {det['Q'].shape}, K {det['K'].shape}, V {det['V'].shape}, scores {det['scores'].shape}")
    except InvalidSequenceError as e:
        st.error(f"❌ {e}")


# ======================================================= TAB 6: Guideline RAG
with tabs[5]:
    st.caption(f"Index: {index.count()} chunks · embeddings: {index.embedder_name} · persisted ChromaDB at outputs/chroma_store")
    examples = ["What are the storage requirements below -20C?", "What dose requires secondary clinician review?",
                "How long should patients be monitored after vaccination?",
                "What should be done if the inflammatory biomarker is elevated?",
                "When must adverse events be documented?", "What are the absolute contraindications?"]
    ex = st.selectbox("Example questions", ["—"] + examples)
    q = st.text_input("Ask the guidelines", "" if ex == "—" else ex)
    if q:
        hits, t = index.query(q, k=k_chunks)
        st.success(f"Retrieved {len(hits)} chunk(s) in {t*1000:.1f} ms")
        for i, h in enumerate(hits, 1):
            with st.expander(f"#{i} · Chunk {h['chunk_index']} · {h['section']} · similarity {h['similarity']:.3f}",
                             expanded=i == 1):
                st.text(h["text"])
    with st.expander("All indexed chunks (token counts & overlap)"):
        ch = pd.DataFrame(index.all_chunks())
        st.dataframe(ch[["id", "section", "n_tokens", "start_token", "end_token"]], hide_index=True,
                     width="stretch")
        st.caption("300–500 token windows, ~50-token overlap, cut points snapped to sentence boundaries.")
    if LATENCY_LOG_PATH.exists():
        with st.expander("Latency log"):
            log = pd.read_csv(LATENCY_LOG_PATH)
            st.dataframe(log.tail(200).iloc[::-1], hide_index=True, width="stretch")
    if st.button("Rebuild index only"):
        info = build_index(backend=embed_backend)
        st.cache_resource.clear()
        st.success(f"Rebuilt: {info['n_chunks']} chunks via {info['embedder']}")


# ======================================================= TAB 7: Dashboard
with tabs[6]:
    if st.button("🔄 Regenerate dashboard from saved outputs"):
        from dashboard import build_dashboard
        build_dashboard()
    p = FIGURES_DIR / "dashboard.png"
    if p.exists():
        st.image(str(p), width="stretch")
        st.download_button("⬇️ dashboard.png", p.read_bytes(), "dashboard.png", "image/png")
    st.caption("Panel A from the saved test predictions, B from the saved attention matrix, C from the latency log "
               "(every query and report in this app is logged). Saved at 150 DPI.")


# ======================================================= TAB 8: About
with tabs[7]:
    st.markdown(f"""
### How the platform works
1. **Data & risk model** — 500 records are validated (7 required columns), imputed, scaled, and used to train
   Logistic Regression and Random Forest. The better model by held-out F1 is saved and scores every patient.
2. **Self-attention engine** — scaled dot-product attention over nucleotide embeddings, from scratch.
3. **Guideline RAG** — the safety guideline is chunked, embedded, stored in ChromaDB and queried per patient profile.
4. **Report generator** — the risk output and retrieved excerpts (only) ground an LLM or the offline rules engine.
   Output must pass the `ClinicalSafetyReport` schema (one retry), then guardrails: dose bound (FR-4.4),
   conservative eligibility, verbatim-citation check and mandatory disclaimer.
5. **Dashboard** — ROC, attention heatmap and latency, built from saved outputs.

### Decision logic (from the guideline)
| Condition | Effect |
|---|---|
| Anaphylaxis / unresolved severe reaction | ⛔ Contraindicated |
| Candidate dose > 100 mcg | Capped to 100 mcg |
| Predicted high risk | Dose capped at 50 mcg (lower-reactogenicity band) |
| Age ≥ 65 with ≥ 2 conditions · ≥ 3 conditions · prior Moderate reaction · dose > 100 with elevated biomarker | ⚠️ Secondary review — not cleared |
| Biomarker above reference limit | ⏸️ Defer; 25 mcg lowest tier only if clinician proceeds |
| Prior Mild/Moderate reaction | 30-min observation (else 15) |

**Assumption:** the guideline gives no numeric biomarker limit; {DEFAULT_BIOMARKER_ULN:g} mg/L is a configurable default.

<div class='disclaimer'>⚠️ {DISCLAIMER}</div>
""", unsafe_allow_html=True)
