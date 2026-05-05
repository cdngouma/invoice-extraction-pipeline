from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd


TARGET_FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "due_date",
    "tax",
    "total",
]

MONEY_FIELDS = {"tax", "total"}
DATE_FIELDS = {"invoice_date", "due_date"}
TEXT_FIELDS = {"vendor_name", "invoice_number"}


def load_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists() and path.suffix == "":
        json_path = path.with_suffix(".json")
        if json_path.exists():
            path = json_path

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_text(value: Any) -> str | None:
    if is_missing(value):
        return None

    value = unicodedata.normalize("NFKC", str(value))
    value = value.strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = value.strip(" .,:;-")

    return value or None


def normalize_invoice_number(value: Any) -> str | None:
    value = normalize_text(value)
    if value is None:
        return None

    value = re.sub(
        r"^(invoice|inv|invoice no|invoice number)\s*[:#-]?\s*",
        "",
        value,
    )
    value = re.sub(r"\s+", "", value)

    return value or None


def parse_date(value: Any) -> str | None:
    if is_missing(value):
        return None

    if isinstance(value, datetime):
        return value.date().isoformat()

    if isinstance(value, date):
        return value.isoformat()

    value = str(value).strip()
    if not value:
        return None

    formats = [
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%Y/%m/%d",
        "%d/%m/%Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass

    return None


def parse_number(value: Any) -> float | None:
    if is_missing(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    value = str(value).strip()
    if not value:
        return None

    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1]

    value = value.upper()
    for token in ["$", "€", "£", "CAD", "USD", "EUR"]:
        value = value.replace(token, "")

    value = value.strip().replace(" ", "")

    if value.startswith("-"):
        negative = True
        value = value[1:]

    # European style: 1.234,56
    if "." in value and "," in value and value.rfind(",") > value.rfind("."):
        value = value.replace(".", "").replace(",", ".")
    # US style: 1,234.56
    elif "." in value and "," in value:
        value = value.replace(",", "")
    # Decimal comma: 1234,56
    elif "," in value:
        value = value.replace(",", ".")

    try:
        number = float(value)
        return -number if negative else number
    except ValueError:
        return None


def normalize_field(field: str, value: Any) -> Any:
    if field == "invoice_number":
        return normalize_invoice_number(value)
    if field in TEXT_FIELDS:
        return normalize_text(value)
    if field in DATE_FIELDS:
        return parse_date(value)
    if field in MONEY_FIELDS:
        return parse_number(value)
    return value


def normalize_ground_truth_record(record: dict[str, Any]) -> dict[str, Any]:
    data = record["data"]
    invoice = data.get("invoice", {})
    subtotal = data.get("subtotal", {})

    row = {
        "file_name": record["file_name"],
        "vendor_name": invoice.get("seller_name"),
        "invoice_number": invoice.get("invoice_number"),
        "invoice_date": invoice.get("invoice_date"),
        "due_date": invoice.get("due_date"),
        "tax": subtotal.get("tax"),
        "total": subtotal.get("total"),
    }

    for field in TARGET_FIELDS:
        row[field] = normalize_field(field, row[field])

    return row


def load_ground_truth_df(path: str | Path) -> pd.DataFrame:
    return pd.DataFrame(normalize_ground_truth_record(r) for r in load_json(path))


def load_extraction_outputs_df(extraction_dir: str | Path) -> pd.DataFrame:
    rows = []

    for path in sorted(Path(extraction_dir).glob("*.json")):
        record = load_json(path)
        parsed = record.get("parsed_fields") or {}

        row = {
            "file_name": record.get("file_name"),
            "extraction_status": record.get("extraction_status"),
            "error": record.get("error"),
        }

        for field in TARGET_FIELDS:
            row[field] = normalize_field(field, parsed.get(field))

        rows.append(row)

    columns = ["file_name", "extraction_status", "error", *TARGET_FIELDS]
    return pd.DataFrame(rows, columns=columns)


def assert_unique_file_names(df: pd.DataFrame, label: str) -> None:
    duplicates = df[df["file_name"].duplicated()]["file_name"].dropna().tolist()
    if duplicates:
        raise ValueError(f"Duplicate file_name values in {label}: {duplicates[:20]}")


def values_match(field: str, truth: Any, pred: Any, tol: float = 0.01) -> bool:
    if is_missing(truth):
        truth = None
    if is_missing(pred):
        pred = None

    if field in MONEY_FIELDS:
        if truth is None and pred is None:
            return True
        if truth is None or pred is None:
            return False
        return abs(float(truth) - float(pred)) <= tol

    return truth == pred


def build_comparison_df(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    df = gt_df.merge(
        pred_df,
        on="file_name",
        how="left",
        suffixes=("_true", "_pred"),
    )

    df["extraction_status"] = df["extraction_status"].fillna("missing_prediction")

    for field in TARGET_FIELDS:
        df[f"{field}_match"] = df.apply(
            lambda row: values_match(
                field,
                row[f"{field}_true"],
                row[f"{field}_pred"],
            ),
            axis=1,
        )

    df["document_exact_match"] = df[[f"{f}_match" for f in TARGET_FIELDS]].all(axis=1)
    df["failed_fields"] = df.apply(
        lambda row: [field for field in TARGET_FIELDS if not row[f"{field}_match"]],
        axis=1,
    )
    df["num_failed_fields"] = df["failed_fields"].apply(len)

    return df


def summarize_metrics(comparison_df: pd.DataFrame, gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    valid_df = comparison_df[comparison_df["extraction_status"] == "validated"]

    missing_predictions = sorted(set(gt_df["file_name"]) - set(pred_df["file_name"]))
    extra_predictions = sorted(set(pred_df["file_name"]) - set(gt_df["file_name"]))

    def field_accuracy(df: pd.DataFrame) -> dict[str, float | None]:
        if len(df) == 0:
            return {field: None for field in TARGET_FIELDS}
        return {field: round(float(df[f"{field}_match"].mean()), 4) for field in TARGET_FIELDS}

    def document_accuracy(df: pd.DataFrame) -> float | None:
        if len(df) == 0:
            return None
        return round(float(df["document_exact_match"].mean()), 4)

    n_total = len(comparison_df)
    n_valid = len(valid_df)

    return {
        "num_documents_total": n_total,
        "num_predictions": len(pred_df),
        "num_documents_validated": n_valid,
        "validation_rate": round(n_valid / n_total, 4) if n_total else None,
        "num_missing_predictions": len(missing_predictions),
        "num_extra_predictions": len(extra_predictions),
        "extraction_status_counts": comparison_df["extraction_status"].value_counts().to_dict(),
        "end_to_end_field_accuracy": field_accuracy(comparison_df),
        "validated_field_accuracy": field_accuracy(valid_df),
        "end_to_end_document_exact_match": document_accuracy(comparison_df),
        "validated_document_exact_match": document_accuracy(valid_df),
        "missing_prediction_files_sample": missing_predictions[:20],
        "extra_prediction_files_sample": extra_predictions[:20],
    }


def evaluate(ground_truth_path: str | Path, extraction_dir: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    gt_df = load_ground_truth_df(ground_truth_path)
    pred_df = load_extraction_outputs_df(extraction_dir)

    assert_unique_file_names(gt_df, "ground truth")
    assert_unique_file_names(pred_df, "predictions")

    # Keep only ground-truth rows for files that were actually evaluated
    gt_df = gt_df[gt_df["file_name"].isin(pred_df["file_name"])].copy()

    comparison_df = build_comparison_df(gt_df, pred_df)
    metrics = summarize_metrics(comparison_df, gt_df, pred_df)

    return metrics, comparison_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate invoice extraction outputs.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--alias", default=None)
    parser.add_argument("--ground-truth-path", default=None)
    parser.add_argument("--extraction-dir", default=None)
    parser.add_argument("--output-dir", default="../data/evaluation_outputs")
    args = parser.parse_args()

    ground_truth_path = args.ground_truth_path or f"../data/ground_truth/ground_truth_{args.split}.json"
    extraction_dir = args.extraction_dir or (
        f"../data/extraction_outputs/{args.split}" + (f"/{args.alias}" if args.alias else "")
    )

    metrics, comparison_df = evaluate(ground_truth_path, extraction_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.split}_{args.alias or 'default'}"
    metrics_path = output_dir / f"{run_name}_metrics.json"
    comparison_path = output_dir / f"{run_name}_comparison.csv"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    comparison_df.to_csv(comparison_path, index=False)
    print(json.dumps(metrics, indent=2))
