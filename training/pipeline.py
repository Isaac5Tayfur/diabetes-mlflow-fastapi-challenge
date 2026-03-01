from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "class"
POSITIVE_LABEL = "tested_positive"
NEGATIVE_LABEL = "tested_negative"
FEATURE_COLUMNS = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]


@dataclass(frozen=True)
class DatasetBundle:
    """Container holding the prepared dataset split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the original challenge dataset and validate the expected schema."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in expected_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset schema mismatch. Missing columns: {missing_columns}")

    return df[expected_columns].copy()


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetBundle:
    """Create a stratified train/test split following the notebook approach."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return DatasetBundle(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def build_training_pipeline(random_state: int = 42) -> Pipeline:
    """Build the production pipeline aligned with the academic notebook."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    random_state=random_state,
                    max_iter=2000,
                    solver="lbfgs",
                ),
            ),
        ]
    )
