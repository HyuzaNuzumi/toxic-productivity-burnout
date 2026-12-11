
from typing import Any

import pandas as pd


def get_feature_columns(
    schema: dict[str, Any],
) -> list[str]:
    """
    Retrieve feature names from the feature schema.
    """
    features = schema.get("features", [])

    feature_columns = [
        feature["name"]
        for feature in features
        if isinstance(feature, dict)
        and feature.get("name")
    ]

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Duplicate feature names found in schema."
        )

    return feature_columns


def validate_feature_columns(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """
    Ensure all required feature columns exist.
    """
    missing_columns = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )


def align_feature_columns(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Select and arrange columns in the expected order.
    """
    validate_feature_columns(
        df,
        feature_columns,
    )

    return df.loc[:, feature_columns].copy()


def separate_features_target(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix (X) and target (y).

    Target is never included in the feature matrix.
    """
    target = schema.get("target")

    if not target:
        raise ValueError(
            "Target column has not been defined in schema."
        )

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found."
        )

    feature_columns = get_feature_columns(schema)

    if target in feature_columns:
        raise ValueError(
            "Target leakage detected: target is listed as a feature."
        )

    X = align_feature_columns(
        df,
        feature_columns,
    )

    y = df[target].copy()

    return X, y


def prepare_features(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare dataset features based on the schema.

    If target is available:
        Return X and y separately.

    If target is not yet defined:
        Return feature matrix only.

    No imputation, encoding, scaling, or feature
    engineering transformations are performed here.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    feature_columns = get_feature_columns(schema)

    validate_feature_columns(
        df,
        feature_columns,
    )

    target = schema.get("target")

    if target is None:
        X = align_feature_columns(
            df,
            feature_columns,
        )

        return {
            "X": X,
            "y": None,
            "feature_columns": feature_columns,
        }

    X, y = separate_features_target(
        df,
        schema,
    )

    return {
        "X": X,
        "y": y,
        "feature_columns": feature_columns,
    }
