
from pathlib import Path
from typing import Any

import json
import pandas as pd


def apply_corrections(
    df: pd.DataFrame,
    corrections: dict[str, dict[Any, Any]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Apply explicitly defined value corrections.

    Example:
        {
            "gender": {
                "M": "Male",
                "F": "Female"
            }
        }

    No correction is applied unless explicitly configured.
    """
    cleaned_df = df.copy()
    cleaning_log = []

    if not corrections:
        return cleaned_df, cleaning_log

    for column, mapping in corrections.items():
        if column not in cleaned_df.columns:
            continue

        before = cleaned_df[column].copy()
        cleaned_df[column] = cleaned_df[column].replace(mapping)

        changed_count = int(
            (before != cleaned_df[column]).sum()
        )

        if changed_count > 0:
            cleaning_log.append({
                "action": "value_correction",
                "column": column,
                "changed_rows": changed_count,
                "rules": {
                    str(key): str(value)
                    for key, value in mapping.items()
                },
            })

    return cleaned_df, cleaning_log


def detect_invalid_numeric_rows(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> pd.Series:
    """
    Identify rows violating explicitly defined numeric min/max rules.

    Missing values are not considered invalid here.
    """
    invalid_mask = pd.Series(
        False,
        index=df.index,
    )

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

        if minimum is not None:
            invalid_mask |= df[column].notna() & (
                df[column] < minimum
            )

        if maximum is not None:
            invalid_mask |= df[column].notna() & (
                df[column] > maximum
            )

    return invalid_mask


def separate_quarantine(
    df: pd.DataFrame,
    invalid_mask: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate invalid records from valid records.

    Original data is not modified.
    """
    cleaned_df = df.loc[~invalid_mask].copy()
    quarantine_df = df.loc[invalid_mask].copy()

    if not quarantine_df.empty:
        quarantine_df.insert(
            0,
            "_source_index",
            quarantine_df.index,
        )

        quarantine_df["_quarantine_reason"] = (
            "Numeric value outside schema limits"
        )

    return cleaned_df, quarantine_df


def detect_duplicates(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Detect duplicated records without removing them.
    """
    duplicate_mask = df.duplicated(keep="first")

    return {
        "duplicate_count": int(duplicate_mask.sum()),
        "duplicate_indices": [
            str(index)
            for index in df.index[duplicate_mask]
        ],
    }


def clean_dataset(
    df: pd.DataFrame,
    schema: dict[str, Any],
    corrections: dict[str, dict[Any, Any]] | None = None,
) -> dict[str, Any]:
    """
    Execute the initial data cleaning pipeline.

    Processing steps:
        1. Copy original dataset.
        2. Apply explicit corrections.
        3. Detect invalid numeric values.
        4. Separate invalid records into quarantine.
        5. Detect duplicates without deleting them.
        6. Generate cleaning summary and log.

    Missing values are preserved.
    Duplicate records are preserved.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    original_df = df.copy(deep=True)

    working_df, correction_log = apply_corrections(
        original_df,
        corrections,
    )

    invalid_mask = detect_invalid_numeric_rows(
        working_df,
        schema,
    )

    cleaned_df, quarantine_df = separate_quarantine(
        working_df,
        invalid_mask,
    )

    duplicate_report = detect_duplicates(
        cleaned_df,
    )

    cleaning_log = correction_log.copy()

    if not quarantine_df.empty:
        cleaning_log.append({
            "action": "quarantine_invalid_rows",
            "affected_rows": len(quarantine_df),
            "reason": "Numeric value outside schema limits",
        })

    if duplicate_report["duplicate_count"] > 0:
        cleaning_log.append({
            "action": "duplicate_detection",
            "affected_rows": duplicate_report[
                "duplicate_count"
            ],
            "note": "Duplicates detected but not removed.",
        })

    missing_values = cleaned_df.isna().sum()

    summary = {
        "original_rows": len(original_df),
        "cleaned_rows": len(cleaned_df),
        "quarantined_rows": len(quarantine_df),
        "duplicate_rows": duplicate_report[
            "duplicate_count"
        ],
        "remaining_missing_values": int(
            missing_values.sum()
        ),
        "total_columns": len(original_df.columns),
    }

    return {
        "cleaned_data": cleaned_df,
        "quarantine_data": quarantine_df,
        "cleaning_log": cleaning_log,
        "duplicate_report": duplicate_report,
        "summary": summary,
    }


def save_cleaning_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Save cleaning metadata as a JSON report.

    DataFrames are excluded from the report.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_data = {
        "summary": report["summary"],
        "cleaning_log": report["cleaning_log"],
        "duplicate_report": report["duplicate_report"],
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_path
