
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FEATURE_SCHEMA_PATH


def load_feature_schema(
    schema_path: Path = FEATURE_SCHEMA_PATH,
) -> dict[str, Any]:
    """
    Load feature schema configuration.

    Returns:
        Dictionary containing schema configuration.
    """
    import json

    if not schema_path.exists():
        raise FileNotFoundError(
            f"Feature schema not found: {schema_path}"
        )

    with schema_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """
    Load a dataset from CSV or Excel.

    Supported formats:
        - CSV
        - XLSX
        - XLS
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(file_path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError(
        f"Unsupported dataset format: {suffix}"
    )


def validate_columns(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Check required columns against the feature schema.
    """
    features = schema.get("features", [])

    expected_columns = [
        feature["name"]
        for feature in features
        if isinstance(feature, dict) and "name" in feature
    ]

    target = schema.get("target")

    if target:
        expected_columns.append(target)

    missing_columns = [
        column
        for column in expected_columns
        if column not in df.columns
    ]

    return {
        "expected_columns": expected_columns,
        "missing_columns": missing_columns,
        "unexpected_columns": [
            column
            for column in df.columns
            if column not in expected_columns
        ],
        "is_valid": len(missing_columns) == 0,
    }


def validate_data_types(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare actual column types with declared schema types.

    Supported declarations:
        - integer
        - float
        - numeric
        - string
        - category
        - boolean
    """
    type_mapping = {
        "integer": "integer",
        "float": "float",
        "numeric": "numeric",
        "string": "string",
        "category": "category",
        "boolean": "boolean",
    }

    results = {}

    for feature in schema.get("features", []):
        if not isinstance(feature, dict):
            continue

        column = feature.get("name")
        expected_type = feature.get("dtype")

        if not column or column not in df.columns:
            continue

        expected_type = type_mapping.get(
            str(expected_type).lower(),
            expected_type,
        )

        actual_type = str(df[column].dtype)

        if expected_type is None:
            continue

        if expected_type == "integer":
            is_valid = pd.api.types.is_integer_dtype(
                df[column]
            )
        elif expected_type == "float":
            is_valid = pd.api.types.is_float_dtype(
                df[column]
            )
        elif expected_type == "numeric":
            is_valid = pd.api.types.is_numeric_dtype(
                df[column]
            )
        elif expected_type == "string":
            is_valid = (
                pd.api.types.is_string_dtype(df[column])
                or df[column].dtype == object
            )
        elif expected_type == "category":
            is_valid = (
                isinstance(df[column].dtype, pd.CategoricalDtype)
                or df[column].dtype == object
                or pd.api.types.is_string_dtype(df[column])
            )
        elif expected_type == "boolean":
            is_valid = pd.api.types.is_bool_dtype(
                df[column]
            )
        else:
            is_valid = None

        results[column] = {
            "expected": expected_type,
            "actual": actual_type,
            "is_valid": is_valid,
        }

    return results


def validate_missing_values(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Report missing values per column.
    """
    missing_count = df.isna().sum()

    return {
        "total_missing": int(missing_count.sum()),
        "missing_by_column": {
            column: int(count)
            for column, count in missing_count.items()
        },
        "missing_percentage": {
            column: round(
                float(count / len(df) * 100), 2
            ) if len(df) > 0 else 0.0
            for column, count in missing_count.items()
        },
    }


def validate_duplicates(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Identify duplicated rows without removing them.
    """
    duplicate_count = int(df.duplicated().sum())

    return {
        "duplicate_rows": duplicate_count,
        "has_duplicates": duplicate_count > 0,
    }


def validate_numeric_values(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """
    Check numeric features against optional min/max rules.

    Rules are only applied when explicitly defined in schema.
    """
    results = {}

    for feature in schema.get("features", []):
        if not isinstance(feature, dict):
            continue

        column = feature.get("name")

        if not column or column not in df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        minimum = feature.get("min")
        maximum = feature.get("max")

        invalid_mask = pd.Series(
            False,
            index=df.index,
        )

        if minimum is not None:
            invalid_mask |= df[column] < minimum

        if maximum is not None:
            invalid_mask |= df[column] > maximum

        results[column] = {
            "min_rule": minimum,
            "max_rule": maximum,
            "invalid_count": int(invalid_mask.sum()),
            "has_invalid_values": bool(
                invalid_mask.any()
            ),
        }

    return results


def generate_data_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Generate basic dataset statistics.
    """
    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "numeric_summary": (
            df.describe(include="number").to_dict()
        ),
        "categorical_summary": (
            df.describe(include=["object", "category"]).to_dict()
            if len(
                df.select_dtypes(
                    include=["object", "category"]
                ).columns
            ) > 0
            else {}
        ),
    }


def validate_dataset(
    df: pd.DataFrame,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the complete dataset validation process.

    This function only reports data quality issues.
    It does not modify or clean the original dataset.
    """
    if schema is None:
        schema = load_feature_schema()

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    column_report = validate_columns(df, schema)
    type_report = validate_data_types(df, schema)
    missing_report = validate_missing_values(df)
    duplicate_report = validate_duplicates(df)
    numeric_report = validate_numeric_values(df, schema)

    type_errors = [
        column
        for column, result in type_report.items()
        if result["is_valid"] is False
    ]

    invalid_numeric_columns = [
        column
        for column, result in numeric_report.items()
        if result["has_invalid_values"]
    ]

    return {
        "is_valid": (
            column_report["is_valid"]
            and len(type_errors) == 0
            and len(invalid_numeric_columns) == 0
        ),
        "data_summary": generate_data_summary(df),
        "columns": column_report,
        "data_types": type_report,
        "missing_values": missing_report,
        "duplicates": duplicate_report,
        "numeric_values": numeric_report,
    }
