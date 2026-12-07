"""
DataLens AI — Data Cleaning & Preparation Lab (`cleaning.py`)

Transforms raw scraped web records into validated, normalized, analysis-ready
datasets with comprehensive before-and-after quality auditing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_products.csv"

RATING_WORD_MAP: Dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
}

CURRENCY_SYMBOL_MAP: Dict[str, str] = {
    "£": "GBP",
    "$": "USD",
    "€": "EUR",
}

PRICE_TIER_BINS = [-0.01, 20.0, 35.0, 50.0, float("inf")]
PRICE_TIER_LABELS = ["Budget (<£20)", "Mid-Range (£20–£35)", "Premium (£35–£50)", "Luxury (>£50)"]


@dataclass
class CleaningAuditStep:
    """Audit record for a single transformation step in the cleaning pipeline."""

    step: str
    issue_detected: str
    action_taken: str
    records_affected: int
    status: str


@dataclass
class CleaningReport:
    """Comprehensive before-and-after report for the Data Cleaning Lab."""

    has_data: bool = False
    before_rows: int = 0
    after_rows: int = 0
    before_columns: int = 0
    after_columns: int = 0
    before_missing_cells: int = 0
    after_missing_cells: int = 0
    missing_by_column_before: Dict[str, int] = field(default_factory=dict)
    missing_by_column_after: Dict[str, int] = field(default_factory=dict)
    duplicates_detected: int = 0
    duplicates_removed: int = 0
    invalid_prices_detected: int = 0
    prices_normalized: int = 0
    invalid_ratings_detected: int = 0
    ratings_standardized: int = 0
    availability_standardized: int = 0
    dtype_summary_before: Dict[str, str] = field(default_factory=dict)
    dtype_summary_after: Dict[str, str] = field(default_factory=dict)
    audit_steps: List[CleaningAuditStep] = field(default_factory=list)
    cleaned_df: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


def _normalize_price_value(raw_val: Any) -> Tuple[Optional[float], str]:
    """Parse a raw price string (e.g., '£51.77', 'Â£51.77') into (float, currency_code)."""
    if pd.isna(raw_val):
        return None, "UNKNOWN"

    text = str(raw_val).strip()
    if not text:
        return None, "UNKNOWN"

    currency = "GBP"
    for sym, code in CURRENCY_SYMBOL_MAP.items():
        if sym in text:
            currency = code
            break

    cleaned_num = re.sub(r"[^0-9.]", "", text)
    if not cleaned_num:
        return None, currency

    # Handle accidental multiple dots if any
    if cleaned_num.count(".") > 1:
        parts = cleaned_num.split(".")
        cleaned_num = parts[0] + "." + "".join(parts[1:])

    try:
        val = round(float(cleaned_num), 2)
        if val < 0:
            return None, currency
        return val, currency
    except ValueError:
        return None, currency


def _standardize_rating_value(raw_val: Any) -> Optional[int]:
    """Convert textual or numeric rating ('Three', '5', etc.) into integer 1..5."""
    if pd.isna(raw_val):
        return None
    text = str(raw_val).strip().lower()
    if text in RATING_WORD_MAP:
        return RATING_WORD_MAP[text]
    match = re.search(r"([1-5])", text)
    if match:
        return int(match.group(1))
    return None


def _standardize_availability(raw_val: Any) -> Tuple[bool, str]:
    """Normalize raw availability text into (in_stock_bool, status_label)."""
    if pd.isna(raw_val):
        return False, "Unknown"
    text = str(raw_val).strip().lower()
    if not text:
        return False, "Unknown"
    if "in stock" in text or "available" in text:
        return True, "In Stock"
    if "out of stock" in text or "unavailable" in text:
        return False, "Out of Stock"
    return False, "Unknown"


def inspect_raw_quality(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute pre-cleaning data quality diagnostics on a raw DataFrame."""
    if raw_df is None or raw_df.empty:
        return {
            "rows": 0,
            "columns": 0,
            "missing_cells": 0,
            "missing_by_column": {},
            "duplicates": 0,
            "invalid_prices": 0,
            "invalid_ratings": 0,
            "dtypes": {},
        }

    df = raw_df.copy()
    # Treat blank strings as missing for accurate detection
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    missing_cells = int(sum(missing_by_col.values()))

    if "product_url" in df.columns:
        dup_mask = df.duplicated(subset=["product_url"], keep="first") & df["product_url"].notna()
        duplicates = int(dup_mask.sum())
    else:
        duplicates = int(df.duplicated().sum())

    invalid_prices = 0
    if "raw_price" in df.columns:
        invalid_prices = int(sum(1 for v in df["raw_price"] if _normalize_price_value(v)[0] is None))

    invalid_ratings = 0
    if "raw_rating" in df.columns:
        invalid_ratings = int(sum(1 for v in df["raw_rating"] if _standardize_rating_value(v) is None))

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": missing_cells,
        "missing_by_column": missing_by_col,
        "duplicates": duplicates,
        "invalid_prices": invalid_prices,
        "invalid_ratings": invalid_ratings,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def clean_dataset(
    raw_df: pd.DataFrame,
    save_to_disk: bool = True,
    output_path: Path = CLEANED_DATA_PATH,
) -> CleaningReport:
    """
    Execute the full DataLens AI data preparation pipeline on raw scraped data.

    Steps:
    1. Schema validation & whitespace normalization
    2. Missing value detection & handling
    3. Duplicate detection & deduplication
    4. Price normalization & currency extraction
    5. Rating standardization (1-5 numeric scale + label)
    6. Availability standardization (boolean + status label)
    7. Analytical feature enrichment (price tiers, title length, value score)
    """
    if raw_df is None or raw_df.empty:
        return CleaningReport(has_data=False)

    before_stats = inspect_raw_quality(raw_df)
    audit_steps: List[CleaningAuditStep] = []

    df = raw_df.copy()

    # Step 1: Schema & string whitespace normalization
    required_cols = [
        "product_id",
        "title",
        "category",
        "raw_price",
        "raw_rating",
        "raw_availability",
        "product_url",
        "image_url",
        "scraped_at",
    ]
    added_cols = 0
    for col in required_cols:
        if col not in df.columns:
            df[col] = np.nan
            added_cols += 1

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    audit_steps.append(
        CleaningAuditStep(
            step="1. Schema & Whitespace Validation",
            issue_detected=f"Checked {len(required_cols)} schema fields ({added_cols} missing columns backfilled)",
            action_taken="Trimmed leading/trailing whitespace and standardized empty strings to NA",
            records_affected=int(len(df)),
            status="Passed",
        )
    )

    # Step 2: Missing value detection & handling
    critical_null_mask = df["title"].isna() | df["product_url"].isna()
    critical_dropped = int(critical_null_mask.sum())
    if critical_dropped > 0:
        df = df.loc[~critical_null_mask].copy()

    cat_filled = int(df["category"].isna().sum())
    df["category"] = df["category"].fillna("Uncategorized")

    avail_filled = int(df["raw_availability"].isna().sum())
    df["raw_availability"] = df["raw_availability"].fillna("Unknown")

    id_filled = int(df["product_id"].isna().sum())
    if id_filled > 0:
        df["product_id"] = df["product_id"].fillna(
            df["title"].str.lower().str.replace(r"[^a-z0-9]+", "-", regex=True)
        )

    audit_steps.append(
        CleaningAuditStep(
            step="2. Missing Value Remediation",
            issue_detected=f"{before_stats['missing_cells']} missing cells detected across raw columns",
            action_taken=(
                f"Dropped {critical_dropped} incomplete identity rows; imputed "
                f"{cat_filled} categories & {avail_filled} availability flags"
            ),
            records_affected=critical_dropped + cat_filled + avail_filled + id_filled,
            status="Cleaned",
        )
    )

    # Step 3: Duplicate detection & removal
    rows_pre_dedupe = len(df)
    df = df.drop_duplicates(subset=["product_url"], keep="first")
    df = df.drop_duplicates(subset=["title", "raw_price"], keep="first").reset_index(drop=True)
    duplicates_removed = rows_pre_dedupe - len(df)

    audit_steps.append(
        CleaningAuditStep(
            step="3. Duplicate Detection & Removal",
            issue_detected=f"{before_stats['duplicates']} URL/record duplicates identified",
            action_taken="Deduplicated by canonical product_url and (title, raw_price), keeping first occurrence",
            records_affected=int(duplicates_removed),
            status="Cleaned" if duplicates_removed > 0 else "Passed (0 Duplicates)",
        )
    )

    # Step 4: Price normalization
    parsed_prices = df["raw_price"].apply(_normalize_price_value)
    df["price"] = pd.to_numeric([p[0] for p in parsed_prices], errors="coerce")
    df["currency"] = [p[1] for p in parsed_prices]

    unparsed_prices = int(df["price"].isna().sum())
    if unparsed_prices > 0:
        df = df.loc[df["price"].notna()].copy()

    df["price"] = df["price"].astype("float64")
    prices_normalized = int(len(df))

    audit_steps.append(
        CleaningAuditStep(
            step="4. Price Normalization & Type Cast",
            issue_detected=f"Currency strings in `raw_price` ({before_stats['invalid_prices']} invalid raw entries)",
            action_taken="Stripped currency symbols (£/$/€), extracted `currency`, cast `price` to float64",
            records_affected=prices_normalized,
            status="Cleaned",
        )
    )

    # Step 5: Rating standardization
    df["rating"] = pd.to_numeric(
        df["raw_rating"].apply(_standardize_rating_value),
        errors="coerce",
    )
    unparsed_ratings = int(df["rating"].isna().sum())
    if unparsed_ratings > 0:
        # Impute with median rating if rare parse failure occurs, otherwise drop
        median_rating = int(df["rating"].median()) if df["rating"].notna().any() else 3
        df["rating"] = df["rating"].fillna(median_rating)

    df["rating"] = df["rating"].astype("int64")
    df["rating_label"] = df["rating"].map(lambda r: f"{r} Star" if r == 1 else f"{r} Stars")

    audit_steps.append(
        CleaningAuditStep(
            step="5. Rating Standardization",
            issue_detected=f"Textual star classes ('One'–'Five') in `raw_rating` ({before_stats['invalid_ratings']} invalid)",
            action_taken="Mapped categorical star labels to validated int64 scale (1–5) + `rating_label`",
            records_affected=int(len(df)),
            status="Cleaned",
        )
    )

    # Step 6: Availability standardization
    avail_parsed = df["raw_availability"].apply(_standardize_availability)
    df["in_stock"] = pd.Series([a[0] for a in avail_parsed], index=df.index, dtype="bool")
    df["availability_status"] = [a[1] for a in avail_parsed]

    audit_steps.append(
        CleaningAuditStep(
            step="6. Availability Normalization",
            issue_detected="Unstructured stock strings in `raw_availability`",
            action_taken="Derived boolean `in_stock` flag and standardized `availability_status`",
            records_affected=int(len(df)),
            status="Cleaned",
        )
    )

    # Step 7: Analytical feature enrichment
    df["price_tier"] = pd.cut(
        df["price"],
        bins=PRICE_TIER_BINS,
        labels=PRICE_TIER_LABELS,
    ).astype(str)
    df["title_length"] = df["title"].astype(str).str.len().astype("int64")
    df["value_score"] = np.where(
        df["price"] > 0,
        np.round((df["rating"] / df["price"]) * 100, 2),
        0.0,
    )

    # Ensure clean column ordering
    ordered_cols = [
        "product_id",
        "title",
        "category",
        "price",
        "currency",
        "price_tier",
        "rating",
        "rating_label",
        "in_stock",
        "availability_status",
        "value_score",
        "title_length",
        "product_url",
        "image_url",
        "scraped_at",
    ]
    existing_ordered = [c for c in ordered_cols if c in df.columns]
    df = df[existing_ordered].reset_index(drop=True)

    audit_steps.append(
        CleaningAuditStep(
            step="7. Analytical Feature Enrichment",
            issue_detected="Raw records lacked price segmentation & value metrics",
            action_taken="Computed `price_tier`, `title_length`, and `value_score` from validated fields",
            records_affected=int(len(df)),
            status="Enriched",
        )
    )

    missing_after_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    after_missing_cells = int(sum(missing_after_by_col.values()))

    if save_to_disk and not df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")

    return CleaningReport(
        has_data=not df.empty,
        before_rows=before_stats["rows"],
        after_rows=int(len(df)),
        before_columns=before_stats["columns"],
        after_columns=int(len(df.columns)),
        before_missing_cells=before_stats["missing_cells"],
        after_missing_cells=after_missing_cells,
        missing_by_column_before=before_stats["missing_by_column"],
        missing_by_column_after=missing_after_by_col,
        duplicates_detected=before_stats["duplicates"],
        duplicates_removed=int(duplicates_removed),
        invalid_prices_detected=before_stats["invalid_prices"],
        prices_normalized=prices_normalized,
        invalid_ratings_detected=before_stats["invalid_ratings"],
        ratings_standardized=int(len(df)),
        availability_standardized=int(len(df)),
        dtype_summary_before=before_stats["dtypes"],
        dtype_summary_after={col: str(dtype) for col, dtype in df.dtypes.items()},
        audit_steps=audit_steps,
        cleaned_df=df,
    )


def load_cleaned_dataset(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the persisted cleaned dataset from disk if it exists."""
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, encoding="utf-8")
        if "price" in df.columns:
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
        if "rating" in df.columns:
            df["rating"] = pd.to_numeric(df["rating"], errors="coerce").astype("Int64")
        if "in_stock" in df.columns:
            df["in_stock"] = df["in_stock"].astype(bool)
        return df
    except Exception:
        return pd.DataFrame()
