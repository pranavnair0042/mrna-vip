"""Module 1b — feature preparation, model training, evaluation and serialization.

FR-1.3  standardize Age, Biomarker_Level, Vaccine_Dose_mcg (fit on training set only)
FR-1.4  80/20 stratified split with a fixed seed
FR-1.5  train Logistic Regression and Random Forest on identical data
FR-1.6  classification report + confusion matrix for both, saved to outputs/
FR-1.7  pick the best model by test F1 and save outputs/risk_model.joblib

The saved artifact is a full sklearn Pipeline (scaler + encoder + model), so
joblib.load(path).predict(raw_feature_frame) works without any extra code.
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from config import (CATEGORICAL_COL, COUNT_COL, FIGURES_DIR, METRICS_PATH, MODEL_PATH,
                    NUMERIC_COLS, OUTPUTS_DIR, RANDOM_SEED, REACTION_LEVELS, TARGET_COL,
                    TEST_PREDICTIONS_PATH, ensure_dirs)

FEATURES = NUMERIC_COLS + [COUNT_COL, CATEGORICAL_COL]
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


def build_preprocessor() -> ColumnTransformer:
    # Prior_Reaction_History is ordinal (None < Mild < Moderate), so an OrdinalEncoder with
    # an explicit order is used instead of LabelEncoder (which would sort alphabetically
    # and place "None" above "Moderate").
    return ColumnTransformer(
        [
            ("scale", StandardScaler(), NUMERIC_COLS),
            ("count", "passthrough", [COUNT_COL]),
            ("history", OrdinalEncoder(categories=[REACTION_LEVELS]), [CATEGORICAL_COL]),
        ],
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor()),
            # min_samples_leaf limits overfitting on a small, noisy 400-row training set
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           random_state=RANDOM_SEED, n_jobs=-1)),
        ]),
    }


def split(df: pd.DataFrame, seed: int = RANDOM_SEED):
    X, y = df[FEATURES], df[TARGET_COL].astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def _plot_confusion(cm: np.ndarray, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Low (0)", "High (1)"])
    ax.set_yticks([0, 1], ["Low (0)", "High (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_importance(pipe: Pipeline) -> dict[str, float]:
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    vals = clf.feature_importances_ if hasattr(clf, "feature_importances_") else clf.coef_[0]
    return {n: float(v) for n, v in zip(names, vals)}


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train both models, evaluate, save artifacts. Returns the metrics dict."""
    ensure_dirs()
    X_train, X_test, y_train, y_test = split(df)
    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    metrics: dict = {"models": {}, "n_train": len(X_train), "n_test": len(X_test)}
    preds_out = pd.DataFrame({"index": X_test.index, "y_true": y_test.values})

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_score = pipe.predict_proba(X_test)[:, 1]
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")

        metrics["models"][name] = {
            "label": MODEL_LABELS[name],
            "f1": float(f1_score(y_test, y_pred)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_score)),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "feature_importance": feature_importance(pipe),
        }
        preds_out[f"{name}_score"] = y_score
        preds_out[f"{name}_pred"] = y_pred

        # FR-1.6 artifacts readable without retraining
        (OUTPUTS_DIR / f"classification_report_{name}.txt").write_text(
            f"{MODEL_LABELS[name]} — held-out test set (n={len(y_test)})\n\n"
            + classification_report(y_test, y_pred, target_names=["Low risk (0)", "High risk (1)"],
                                    zero_division=0)
            + f"\nConfusion matrix [[TN, FP], [FN, TP]]:\n{cm}\n"
        )
        _plot_confusion(cm, f"{MODEL_LABELS[name]} — Confusion Matrix",
                        FIGURES_DIR / f"confusion_matrix_{name}.png")

    # FR-1.7: select by test-set F1 (ties broken by ROC AUC)
    best = max(metrics["models"],
               key=lambda n: (metrics["models"][n]["f1"], metrics["models"][n]["roc_auc"]))
    metrics["selected_model"] = best
    preds_out["selected_score"] = preds_out[f"{best}_score"]
    preds_out["selected_pred"] = preds_out[f"{best}_pred"]

    joblib.dump(models[best], MODEL_PATH)
    preds_out.to_csv(TEST_PREDICTIONS_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    (OUTPUTS_DIR / "classification_report_selected.txt").write_text(
        (OUTPUTS_DIR / f"classification_report_{best}.txt").read_text())
    _plot_confusion(np.array(metrics["models"][best]["confusion_matrix"]),
                    f"Selected: {MODEL_LABELS[best]}", FIGURES_DIR / "confusion_matrix.png")
    return metrics


def load_model(path=MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


def predict_patient(model: Pipeline, patient: dict) -> tuple[str, float]:
    """Return (risk_label, probability_of_high_risk) for one patient dict."""
    row = pd.DataFrame([{f: patient[f] for f in FEATURES}])
    p = float(model.predict_proba(row)[0, 1])
    return ("High" if p >= 0.5 else "Low"), p


def dose_response(model: Pipeline, patient: dict, doses=None) -> pd.DataFrame:
    """Model-predicted high-risk probability across candidate doses for one patient."""
    doses = np.arange(25, 151, 5) if doses is None else np.asarray(doses)
    rows = pd.DataFrame([{**{f: patient[f] for f in FEATURES}, "Vaccine_Dose_mcg": float(d)}
                         for d in doses])
    return pd.DataFrame({"dose_mcg": doses, "risk_probability": model.predict_proba(rows)[:, 1]})


if __name__ == "__main__":
    from config import RAW_DATA_PATH
    from data_pipeline import load_and_clean

    data, _ = load_and_clean(RAW_DATA_PATH)
    m = train_and_evaluate(data)
    for n, v in m["models"].items():
        print(f"{v['label']:20s} F1={v['f1']:.3f} AUC={v['roc_auc']:.3f} acc={v['accuracy']:.3f}")
    print("Selected:", m["selected_model"])
