"""Module 1a — loading, validating, profiling and cleaning patient records.

FR-1.1  validate all 7 required columns, raising a named error.
FR-1.2  impute Biomarker_Level with the median and Prior_Reaction_History with the mode.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import (CATEGORICAL_COL, CLEAN_DATA_PATH, REACTION_LEVELS,
                    REQUIRED_COLUMNS, NUMERIC_COLS)


class MissingColumnError(ValueError):
    """Raised when the patient CSV is missing one or more required columns."""

    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__(
            "patient_records.csv is missing required column(s): "
            + ", ".join(f"'{c}'" for c in missing)
        )


def read_raw(path_or_buffer) -> pd.DataFrame:
    """Read the CSV treating ONLY empty cells as missing.

    Pandas' defaults turn the literal string "None" into NaN, which would wipe out
    the most common Prior_Reaction_History category (291 rows). We therefore disable
    the default NA strings and treat blanks as the only missing marker.
    """
    return pd.read_csv(path_or_buffer, keep_default_na=False, na_values=[""])


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise MissingColumnError(missing)


def load_and_validate(path_or_buffer) -> pd.DataFrame:
    df = read_raw(path_or_buffer)
    validate_columns(df)
    bad = set(df[CATEGORICAL_COL].dropna()) - set(REACTION_LEVELS)
    if bad:
        raise ValueError(f"Unexpected {CATEGORICAL_COL} values: {sorted(bad)}")
    return df


def profile(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "describe": df.describe().round(3),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Impute missing values.

    Imputation (not row removal) is used because dropping ~7% of a 500-row dataset
    loses signal; the median is robust to the right-skew of Biomarker_Level, and the
    mode is the natural choice for a categorical column.
    """
    df = df.copy()
    fill_values: dict = {}
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            fill_values[col] = float(df[col].median())
            df[col] = df[col].fillna(fill_values[col])
    mode = df[CATEGORICAL_COL].mode()[0]
    fill_values[CATEGORICAL_COL] = mode
    df[CATEGORICAL_COL] = df[CATEGORICAL_COL].fillna(mode)
    assert int(df.isnull().sum().sum()) == 0, "Cleaning left missing values"
    return df, fill_values


def load_and_clean(path, save_clean: bool = True) -> tuple[pd.DataFrame, dict]:
    df = load_and_validate(path)
    cleaned, fills = clean(df)
    if save_clean:
        Path(CLEAN_DATA_PATH).parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(CLEAN_DATA_PATH, index=False)
    return cleaned, fills
