import json
import re
import pandas as pd
import numpy as np

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

RAW = BASE / "data"
CLEAN = RAW / "clean"
OUTPUT = BASE / "outputs"

CLEAN.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)


def normalize_columns(df):
    df.columns = [
        re.sub(r"_+", "_", c.strip().lower().replace(" ", "_"))
        for c in df.columns
    ]
    return df


def clean_subscribers():

    df = pd.read_csv(RAW / "raw_subscribers.csv")

    raw_rows = len(df)

    df = normalize_columns(df)

    # Normalize strings
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    # Remove exact duplicates
    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first")
    print("After exact duplicate removal:", len(df))

    # Normalize contract types
    contract_mapping = {
        "month-to-month": "Month-to-Month",
        "month to month": "Month-to-Month",
        "mnth-to-month": "Month-to-Month",
        "one-year": "One-Year",
        "one year": "One-Year",
        "two-year": "Two-Year",
        "two year": "Two-Year"
    }

    df["contract"] = (
        df["contract"]
        .astype(str)
        .str.lower()
        .str.strip()
        .replace(contract_mapping)
    )

    # Normalize autopay
    df["autopay"] = (
        df["autopay"]
        .astype("string")
        .str.lower()
        .str.strip()
        .map({
            "yes": True,
            "true": True,
            "1": True,
            "no": False,
            "false": False,
            "0": False
        })
    )

    # Numeric conversions
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid values become missing
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = np.nan

    df.loc[
        df["monthly_charges_inr"] < 0,
        "monthly_charges_inr"
    ] = np.nan

    df.loc[
        ~df["support_calls_30d"].between(0, 12),
        "support_calls_30d"
    ] = np.nan

    # Impute numerical missing values
    for col in ["tenure_months", "support_calls_30d"]:

        median = df[col].median()

        df[col] = df[col].fillna(median)
        print("After numeric cleaning:", len(df))

    # Contract-wise monthly charge imputation
    df["monthly_charges_inr"] = (
        df.groupby("contract")["monthly_charges_inr"]
        .transform(lambda x: x.fillna(x.median()))
    )

    # Remaining missing values: global median
    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(
            df["monthly_charges_inr"].median()
        )
    )

    # Parse dates
    for col in ["signup_date", "last_updated"]:

        if col in df.columns:
            df[col] = pd.to_datetime(
                df[col],
                errors="coerce"
            )

    # Remove invalid required records
    df = df.dropna(
        subset=["subscriber_id", "plan_id", "contract"]
    )
    # Enforce valid plan references
    plans_df = pd.read_csv(RAW / "plans.csv")

    valid_plan_ids = set(
        plans_df["plan_id"].dropna()
    )

    invalid_plan_count = (
        ~df["plan_id"].isin(valid_plan_ids)
    ).sum()

    print("Invalid plan records removed:", invalid_plan_count)

    df = df[
        df["plan_id"].isin(valid_plan_ids)
    ].copy()
    print("After required-field filtering:", len(df))

    # Remove impossible billing values
    df = df[
        (df["total_billed_inr"].isna()) |
        (df["total_billed_inr"] >= 0)
    ]
    print("After billing validation:", len(df))

    # Keep the latest subscriber record
    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    df = df.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    output = CLEAN / "subscribers.csv"

    print("\nPLAN REFERENCE AUDIT")

    valid_plans = set(
        pd.read_csv(RAW / "plans.csv")["plan_id"]
    )

    invalid_plans = ~df["plan_id"].isin(valid_plans)

    print("Invalid plan references:", invalid_plans.sum())

    print("Invalid plan IDs:")
    print(df.loc[invalid_plans, "plan_id"].value_counts())

    print("\nFINAL SUBSCRIBER COUNT:", len(df))

    df.to_csv(output, index=False)

    return {
        "raw_rows": raw_rows,
        "exact_duplicates": exact_duplicates,
        "clean_rows": len(df),
        "missing_values": int(df.isna().sum().sum())
    }
    print("After subscriber deduplication:", len(df))

def clean_usage():

    df = pd.read_csv(RAW / "monthly_usage.csv")

    df = normalize_columns(df)

    print("Original usage columns:", df.columns.tolist())

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    # Remove exact duplicates
    df = df.drop_duplicates(keep="first")

    # Correct column name: data_gb
    df["data_gb"] = pd.to_numeric(
        df["data_gb"],
        errors="coerce"
    )

    df["month"] = pd.to_datetime(
        df["month"],
        errors="coerce"
    )

    # Remove invalid records
    df = df.dropna(
        subset=["subscriber_id", "month", "data_gb"]
    )

    df = df[df["data_gb"] >= 0]

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    df.to_csv(
        CLEAN / "monthly_usage.csv",
        index=False
    )

    return len(df)

def clean_tickets():

    df = pd.read_csv(
        RAW / "raw" / "tickets.csv"
    )
    df = normalize_columns(df)

    subscribers = pd.read_csv(
        CLEAN / "subscribers.csv"
    )

    valid_ids = set(
        subscribers["subscriber_id"].astype(str)
    )

    df["subscriber_id"] = df["subscriber_id"].astype(str)

    df = df.drop_duplicates(
        subset=["ticket_id"],
        keep="first"
    )

    df = df[
        df["subscriber_id"].isin(valid_ids)
    ]

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["ticket_id", "subscriber_id", "created_at"]
    )

    df = df.sort_values(
        ["created_at", "ticket_id"]
    ).reset_index(drop=True)

    df.to_csv(
        CLEAN / "tickets.csv",
        index=False
    )

    return len(df)


def main():

    subscriber_report = clean_subscribers()

    usage_count = clean_usage()

    ticket_count = clean_tickets()

    report = {
        "subscribers": subscriber_report,
        "monthly_usage_clean_rows": usage_count,
        "tickets_clean_rows": ticket_count
    }

    with open(
        OUTPUT / "clean_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            default=str
        )

    print("\nDATA CLEANING COMPLETE")

    print(json.dumps(
        report,
        indent=4,
        default=str
    ))


if __name__ == "__main__":
    main()