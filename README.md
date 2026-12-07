# mRNA-VIP — Vaccine Clinical Safety & Dosage Intelligence Platform

An AI-powered clinical intelligence platform that analyzes patient data, vaccine dosage, biomarkers,
medical conditions and prior reactions to assess potential safety risks and support data-driven
vaccine dosage decisions — with a Streamlit application on top.

> ⚠️ **Student engineering project — not real clinical guidance.** Every report carries this disclaimer.

![Patient assessment](docs/app_patient_assessment.png)

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # optional: add an LLM API key
streamlit run app.py
```

On first launch the app runs the whole pipeline automatically (clean data → train models → attention →
build the RAG index → sample reports → dashboard). You can also run it from the command line:

```bash
python src/pipeline.py              # --backend auto | tfidf | sentence-transformers
pytest -q                           # 34 acceptance tests mapped to the PRD's FR-x.y requirements
```

## What the app does

| Tab | Purpose |
|---|---|
| 🩺 **Patient Assessment** | Pick a record or enter a new patient → predicted reaction risk, guideline status, dose–risk what-if curve, and a full schema-validated safety report (JSON + Markdown download) |
| 📋 **Batch Screening** | Scores all patients (or an uploaded CSV): eligible / secondary review / defer / contraindicated, recommended dose, flags; CSV export |
| 📊 **Data Explorer** | Profiling, missing values, imputation, class balance, distributions, correlations; CSV upload with column validation |
| 🤖 **Risk Model** | Logistic Regression vs Random Forest: F1, AUC, CV, ROC, confusion matrices, coefficients/importances |
| 🧬 **Attention Engine** | From-scratch scaled dot-product self-attention on any A/C/G/U sequence, 1–4 heads, row-sum check |
| 📚 **Guideline RAG** | Ask the safety guideline questions; top-k chunks with similarity and latency |
| 📈 **Dashboard** | The 3-panel figure (ROC · attention · latency) at 150 DPI |

## Architecture

```
patient_records.csv ─► [1] data_pipeline + risk_model ─► risk label & probability ─┐
mRNA sequence ───────► [2] attention ─► attention heatmap                          │
guidelines.txt ──────► [3] rag_index (ChromaDB) ─► retrieved excerpts ─────────────┤
                                                                                   ▼
                           [4] report_generator (LLM or offline rules engine)
                               └─ Pydantic schema · 1 retry · guardrails ─► report .json + .md
                           [5] dashboard ─► outputs/figures/dashboard.png
```

```
src/
  config.py            paths & constants
  data_pipeline.py     FR-1.1/1.2  validation, profiling, imputation
  risk_model.py        FR-1.3–1.7  pipelines, training, evaluation, dose–response
  attention.py         FR-2.x      self-attention (+ multi-head bonus)
  embeddings.py        sentence-transformers / offline TF-IDF-LSA embedders
  rag_index.py         FR-3.x      chunking, ChromaDB index, queries, latency log
  guideline_rules.py   deterministic rules tied to verbatim guideline sentences
  schemas.py           FR-4.1      ClinicalSafetyReport
  report_generator.py  FR-4.2–4.6  prompts, LLM backends, validation/retry, guardrails, saving
  dashboard.py         FR-5.x
  pipeline.py          end-to-end runner
app.py                 Streamlit UI
tests/                 acceptance tests per FR
```

## Results (seed 42, held-out test set n=100)

| Model | Test F1 | Accuracy | ROC AUC |
|---|---|---|---|
| **Logistic Regression (selected)** | **0.702** | 0.720 | 0.767 |
| Random Forest | 0.673 | 0.680 | 0.744 |

Logistic Regression wins: risk rises roughly monotonically and additively with biomarker level,
pre-existing conditions, dose and age, which a linear model captures with few parameters; the forest's
extra flexibility mostly fits noise on 400 training rows.

## Decision logic (grounded in the guideline)

| Condition | Effect | Guideline |
|---|---|---|
| Known anaphylaxis / unresolved severe reaction | ⛔ Contraindicated | 3.1 |
| Candidate dose > 100 mcg | Dose capped at 100 mcg | 2.1 |
| Model predicts high risk | Dose capped at 50 mcg (lower-reactogenicity band) | 2.1 |
| Age ≥ 65 with ≥ 2 conditions; ≥ 3 conditions; prior Moderate reaction; dose > 100 with elevated biomarker | ⚠️ Secondary clinician review — platform does not clear | 2.2, 3.2 |
| Biomarker above reference limit | ⏸️ Defer (25 mcg lowest tier only if the clinician proceeds) | 2.3 |
| Prior Mild/Moderate reaction | 30-minute observation (else 15) | 3.3 |
| Age < 12 | Not cleared (pediatric product; model trained on 18–85) | 2.2 |

**Guardrails applied to every report (LLM or offline):** dose above the profile's guideline bound →
rejected and `Eligible_For_Vaccine=false` (FR-4.4); eligibility never set to true when the rules engine
doesn't clear the patient; every citation must appear verbatim in the retrieved excerpts (invented ones
are removed); the disclaimer is always present.

## Design notes & assumptions

- **"None" is not missing.** Pandas' default CSV reader turns the string `None` into NaN, which would
  make 308 reaction histories "missing" instead of 17. The loader treats only blank cells as missing.
- **Biomarker threshold.** The guideline says "meaningfully above the normal reference range" without a
  number. The default limit is **10 mg/L** (adjustable in the sidebar) and is passed to the LLM as a
  screening lab flag.
- **Units.** The PRD schema field is `Recommended_Dose_mg`; doses everywhere else are mcg, so the field
  holds milligrams (50 mcg = 0.05 mg) and the UI shows both.
- **Encoding.** `Prior_Reaction_History` is ordinal-encoded None < Mild < Moderate (a LabelEncoder would
  sort alphabetically and put "None" above "Moderate").
- **Chunking.** The guideline is ~920 tokens, so 300–500-token chunks give 3 chunks; cut points snap to
  sentence ends and overlap is 50 tokens.
- **Embeddings.** `auto` uses `all-MiniLM-L6-v2` when it can be downloaded, otherwise an offline
  TF-IDF + LSA embedder, so the app always runs. Click **Rebuild full pipeline** after switching.
- **LLM backends.** Anthropic or OpenAI via API key; the offline rules engine produces the same schema
  without any key.

## Limitations

1. 500 synthetic rows with a noisy target cap model performance (AUC ≈ 0.77); no calibration or external validation.
2. The guideline is small, so retrieval returns most of it; a larger corpus would test recall properly.
3. Attention weights are random (untrained) — the module demonstrates the mechanism, not biology.
4. Rules and thresholds come from a teaching document, not real regulatory guidance.
