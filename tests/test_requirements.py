"""Acceptance tests mapped to the PRD functional requirements (FR-x.y).

Run from the project root:  pytest -q
(Requires the pipeline outputs: python src/pipeline.py)
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from attention import InvalidSequenceError, encode_sequence, run_attention, self_attention  # noqa: E402
from config import (CLEAN_DATA_PATH, DISCLAIMER, FIGURES_DIR, MODEL_PATH, OUTPUTS_DIR, RAW_DATA_PATH,  # noqa: E402
                    REPORTS_DIR, TEST_PREDICTIONS_PATH)
from data_pipeline import MissingColumnError, clean, load_and_validate  # noqa: E402
from guideline_rules import evaluate  # noqa: E402
from rag_index import GuidelineIndex, chunk_text, query_guidelines  # noqa: E402
from report_generator import ReportGenerationError, generate_report, save_report  # noqa: E402
from risk_model import FEATURES, build_preprocessor, split  # noqa: E402
from schemas import ClinicalSafetyReport  # noqa: E402

GUIDE = (Path(__file__).resolve().parent.parent / "data" / "mrna_safety_guidelines.txt").read_text()


@pytest.fixture(scope="module")
def data():
    return clean(load_and_validate(RAW_DATA_PATH))[0]


@pytest.fixture(scope="module")
def index():
    return GuidelineIndex()


# ----------------------------------------------------------------- Module 1
def test_fr_1_1_missing_column_named():
    df = pd.read_csv(RAW_DATA_PATH, keep_default_na=False, na_values=[""]).drop(columns=["Vaccine_Dose_mcg"])
    buf = io.StringIO(df.to_csv(index=False))
    with pytest.raises(MissingColumnError, match="Vaccine_Dose_mcg"):
        load_and_validate(buf)


def test_fr_1_2_no_missing_after_cleaning(data):
    assert data.isnull().sum().sum() == 0
    assert pd.read_csv(CLEAN_DATA_PATH, keep_default_na=False, na_values=[""]).isnull().sum().sum() == 0


def test_fr_1_2_none_is_a_category_not_missing():
    raw = load_and_validate(RAW_DATA_PATH)
    assert raw["Prior_Reaction_History"].isnull().sum() == 17  # ~3.5%, as the PRD states
    assert (raw["Prior_Reaction_History"] == "None").sum() > 250


def test_fr_1_3_scaling_on_training_set(data):
    X_train, *_ = split(data)
    Z = build_preprocessor().fit_transform(X_train)[:, :3]
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-9)


def test_fr_1_4_split_reproducible(data):
    a, b = split(data), split(data)
    assert list(a[0].index) == list(b[0].index) and list(a[1].index) == list(b[1].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.02  # stratified


def test_fr_1_5_1_6_artifacts_for_both_models():
    for name in ["logistic_regression", "random_forest"]:
        assert (OUTPUTS_DIR / f"classification_report_{name}.txt").read_text()
        assert (FIGURES_DIR / f"confusion_matrix_{name}.png").exists()


def test_fr_1_7_model_reload_matches(data):
    model = joblib.load(MODEL_PATH)
    preds = pd.read_csv(TEST_PREDICTIONS_PATH)
    X = data.loc[preds["index"], FEATURES]
    assert np.allclose(model.predict_proba(X)[:, 1], preds["selected_score"])


# ----------------------------------------------------------------- Module 2
def test_fr_2_1_encode_shape():
    assert encode_sequence("ACGU").shape == (4, 8)


def test_fr_2_2_reject_invalid():
    with pytest.raises(InvalidSequenceError):
        encode_sequence("ACGX")
    with pytest.raises(InvalidSequenceError):
        run_attention("ACG")  # too short


@pytest.mark.parametrize("seq", ["ACGUACGUACGGCUA", "AUGGCUACGUUAGCCGAUCGUA", "GGGGGCCCCCAAAAAUUUUU"])
def test_fr_2_3_2_4_shape_and_rows(seq):
    w, _, _ = self_attention(encode_sequence(seq))
    assert w.shape == (len(seq), len(seq))
    assert np.allclose(w.sum(axis=1), 1.0)


def test_fr_2_5_heatmap_exists():
    Image.open(FIGURES_DIR / "attention_heatmap.png").verify()


# ----------------------------------------------------------------- Module 3
def test_fr_3_1_chunk_sizes_and_overlap():
    chunks = chunk_text(GUIDE)
    assert all(300 <= c.n_tokens <= 500 for c in chunks)
    assert all(b.start_token < a.end_token for a, b in zip(chunks, chunks[1:]))


def test_fr_3_2_one_embedding_per_chunk(index):
    assert index.count() == len(chunk_text(GUIDE))


QUESTIONS = ["What are the storage requirements below -20C?", "What dose requires secondary clinician review?",
             "How long should patients be monitored after vaccination?",
             "What should be done if the inflammatory biomarker is elevated?",
             "When must adverse events be documented?"]


@pytest.mark.parametrize("q", QUESTIONS)
def test_fr_3_3_3_4_3_5_fresh_reload_query(q):
    idx = GuidelineIndex()  # fresh reload from disk, no re-embedding
    hits, t = idx.query(q, k=3, log=False)
    sims = [h["similarity"] for h in hits]
    assert len(hits) == 3 and sims == sorted(sims, reverse=True)
    assert 0 < t < 5


def test_fr_3_4_prd_signature(index):
    chunks, t = query_guidelines("dose above 100 micrograms", k=2, index=index)
    assert len(chunks) == 2 and all(isinstance(c, str) for c in chunks) and t > 0


# ----------------------------------------------------------------- Module 4
GOOD = {"Eligible_For_Vaccine": True, "Recommended_Dose_mg": 0.05, "Reasoning_Steps": ["ok"],
        "FDA_Safety_Warnings_Cited": ["x"], "Disclaimer": DISCLAIMER}


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GOOD.items() if k != "Reasoning_Steps"},
    {**GOOD, "Eligible_For_Vaccine": "yes"},
    {**GOOD, "Recommended_Dose_mg": "fifty"},
    {**GOOD, "Extra_Field": 1},
])
def test_fr_4_1_schema_rejects(bad):
    with pytest.raises(ValidationError):
        ClinicalSafetyReport(**bad)


PATIENT = {"Patient_ID": "T1", "Age": 40, "Biomarker_Level": 4.0, "Pre_Existing_Conditions": 0,
           "Vaccine_Dose_mcg": 60.0, "Prior_Reaction_History": "None"}


def test_fr_4_2_prompt_only_grounding():
    captured = {}

    def fake(system, user):
        captured["user"] = user
        return json.dumps(GOOD)
    generate_report(PATIENT, "Low", 0.2, ["CHUNK-ONE text", "CHUNK-TWO text"], backend="mock", llm_fn=fake)
    assert "CHUNK-ONE" in captured["user"] and "probability of high reaction = 0.20" in captured["user"]


def test_fr_4_3_retry_once_then_succeed():
    calls = []

    def flaky(system, user):
        calls.append(1)
        return "not json at all" if len(calls) == 1 else json.dumps(GOOD)
    res = generate_report(PATIENT, "Low", 0.2, [GUIDE], backend="mock", llm_fn=flaky)
    assert len(calls) == 2 and res.attempts == 2


def test_fr_4_3_retry_once_then_fail():
    calls = []

    def broken(system, user):
        calls.append(1)
        return '{"Eligible_For_Vaccine": "maybe"}'
    with pytest.raises(ReportGenerationError):
        generate_report(PATIENT, "Low", 0.2, [GUIDE], backend="mock", llm_fn=broken)
    assert len(calls) == 2


def test_fr_4_4_dose_above_bound_rejected():
    over = {**GOOD, "Recommended_Dose_mg": 0.12}  # 120 mcg > 100 mcg guideline bound

    res = generate_report({**PATIENT, "Vaccine_Dose_mcg": 120.0}, "Low", 0.2, [GUIDE],
                          backend="mock", llm_fn=lambda s, u: json.dumps(over))
    assert res.report.Eligible_For_Vaccine is False
    assert res.report.Recommended_Dose_mg <= 0.1


def test_fr_4_4_offline_never_exceeds_bound(data):
    for _, r in data.iterrows():
        o = evaluate(r.to_dict(), "Low", 0.3, None)
        assert o.recommended_dose_mcg <= 100


def test_fr_4_5_and_4_6_disclaimer_and_files(data, index):
    from rag_index import retrieve_for_patient
    for pid in ["P0001", "P0006", "P0222", "P0012", "P0141"]:
        p = data[data.Patient_ID == pid].iloc[0].to_dict()
        hits, _, _ = retrieve_for_patient(p, p["Biomarker_Level"] > 10, index=index)
        res = generate_report(p, "High", 0.7, [h["text"] for h in hits])
        assert res.report.Disclaimer.strip()
        j, m = save_report(res, p, "High", 0.7)
        assert j.exists() and m.exists() and j.stem == m.stem
        ClinicalSafetyReport.model_validate_json(j.read_text())


def test_hallucinated_citations_removed():
    fake = {**GOOD, "FDA_Safety_Warnings_Cited": ["Doses up to 300 micrograms are always safe."]}
    res = generate_report(PATIENT, "Low", 0.2, [GUIDE], backend="mock", llm_fn=lambda s, u: json.dumps(fake))
    assert "300 micrograms" not in " ".join(res.report.FDA_Safety_Warnings_Cited)


# ----------------------------------------------------------------- Module 5
def test_fr_5_1_5_3_dashboard():
    img = Image.open(FIGURES_DIR / "dashboard.png")
    assert img.info.get("dpi", (0, 0))[0] >= 149.9


def test_fr_5_2_dashboard_reads_saved_outputs(tmp_path):
    from dashboard import build_dashboard
    fig, p = build_dashboard(tmp_path / "d.png")
    assert len(fig.axes) >= 3 and p.exists()
