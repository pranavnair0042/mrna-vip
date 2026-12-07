"""Run the full pipeline end-to-end: python src/pipeline.py [--backend auto|tfidf|sentence-transformers]"""
from __future__ import annotations

import argparse
import shutil

import pandas as pd

from attention import save_attention
from config import CHROMA_DIR, LATENCY_LOG_PATH, RAW_DATA_PATH, ensure_dirs
from dashboard import build_dashboard
from data_pipeline import load_and_clean
from guideline_rules import DEFAULT_BIOMARKER_ULN
from rag_index import build_index, get_index, retrieve_for_patient
from report_generator import generate_report, save_report
from risk_model import load_model, predict_patient, train_and_evaluate

TEST_QUESTIONS = [
    "What are the storage requirements below -20C?",
    "What dose requires secondary clinician review?",
    "How long should patients be monitored after vaccination?",
    "What should be done if the inflammatory biomarker is elevated?",
    "When must adverse events be documented and reported?",
    "What are the absolute contraindications?",
]


def run_all(embed_backend: str = "auto", fresh_latency_log: bool = True, verbose: bool = True) -> dict:
    ensure_dirs()
    say = print if verbose else (lambda *a, **k: None)
    if fresh_latency_log and LATENCY_LOG_PATH.exists():
        LATENCY_LOG_PATH.unlink()

    df, fills = load_and_clean(RAW_DATA_PATH)
    say(f"[1] Cleaned {len(df)} rows; imputed with {fills}")
    m = train_and_evaluate(df)
    say(f"[1] Selected model: {m['selected_model']} (F1 {m['models'][m['selected_model']]['f1']:.3f})")

    seq, _ = save_attention()
    say(f"[2] Attention heatmap for {seq}")

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    info = build_index(backend=embed_backend)
    idx = get_index(refresh=True)
    say(f"[3] Indexed {info['n_chunks']} chunks with {info['embedder']}")
    rows = []
    for q in TEST_QUESTIONS:
        hits, t = idx.query(q, k=3)
        rows.append({"question": q, "top_chunk": hits[0]["chunk_index"],
                     "top_section": hits[0]["section"], "similarity": round(hits[0]["similarity"], 3),
                     "latency_s": round(t, 4)})
    say(pd.DataFrame(rows).to_string(index=False))

    model = load_model()
    for pid in ["P0001", "P0006", "P0222", "P0012", "P0141"]:
        p = df[df.Patient_ID == pid].iloc[0].to_dict()
        label, prob = predict_patient(model, p)
        hits, _, _ = retrieve_for_patient(p, p["Biomarker_Level"] > DEFAULT_BIOMARKER_ULN, index=idx)
        res = generate_report(p, label, prob, [h["text"] for h in hits], backend="offline")
        save_report(res, p, label, prob)
    say("[4] Sample reports saved to outputs/reports/")

    _, path = build_dashboard()
    say(f"[5] Dashboard saved to {path}")
    return {"metrics": m, "index": info, "retrieval_tests": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "tfidf", "sentence-transformers"])
    run_all(ap.parse_args().backend)
