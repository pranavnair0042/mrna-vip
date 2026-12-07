"""Central paths and constants for the mRNA-VIP platform."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
CHROMA_DIR = OUTPUTS_DIR / "chroma_store"

RAW_DATA_PATH = DATA_DIR / "patient_records.csv"
CLEAN_DATA_PATH = DATA_DIR / "patient_records_clean.csv"
GUIDELINES_PATH = DATA_DIR / "mrna_safety_guidelines.txt"

MODEL_PATH = OUTPUTS_DIR / "risk_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
TEST_PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
ATTENTION_PATH = OUTPUTS_DIR / "attention_result.npz"
LATENCY_LOG_PATH = OUTPUTS_DIR / "latency_log.csv"

# ---- Dataset schema (PRD Section 5.2) ----
ID_COL = "Patient_ID"
NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]
COUNT_COL = "Pre_Existing_Conditions"
CATEGORICAL_COL = "Prior_Reaction_History"
TARGET_COL = "Reaction_Score"
REQUIRED_COLUMNS = [ID_COL, "Age", "Biomarker_Level", COUNT_COL,
                    "Vaccine_Dose_mcg", CATEGORICAL_COL, TARGET_COL]
REACTION_LEVELS = ["None", "Mild", "Moderate"]  # ordinal order

RANDOM_SEED = 42

DISCLAIMER = ("Student engineering project output — not real clinical guidance. "
              "This report was produced by an AI learning project and must never be used "
              "for real medical or vaccination decisions.")


def ensure_dirs() -> None:
    for d in (DATA_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
