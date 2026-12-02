from pathlib import Path
import numpy as np
import pandas as pd


def create_messy_retail_dataset(raw_path: Path) -> pd.DataFrame:
    """Create a realistic messy retail dataset (or derive messy noise from Superstore if present)."""
    superstore_candidates = [
        raw_path.parent / "Sample - Superstore.csv",
        raw_path.parent / "superstore.csv",
    ]
    found = [p for p in superstore_candidates if p.exists()]
    rng = np.random.default_rng(42)

    if found:
        try:
            base = pd.read_csv(found[0], encoding="utf-8").head(300).copy()
        except UnicodeDecodeError:
            base = pd.read_csv(found[0], encoding="latin1").head(300).copy()
        df = pd.DataFrame({
            "Order_ID": base["Order ID"].astype(str),
            "Customer_Name": base["Customer Name"].astype(str),
            "Segment": base["Segment"].astype(str),
            "Order_Date": base["Order Date"].astype(str),
            "Region": base["Region"].astype(str),
            "Sales": base["Sales"].astype(str),
            "Quantity": base["Quantity"].astype(float),
            "Discount": base["Discount"].astype(float),
        })
    else:
        n = 250
        df = pd.DataFrame({
            "Order_ID": [f"ORD-{1000 + i}" for i in range(n)],
            "Customer_Name": rng.choice(["Aarav Sharma", "Priya Nair", "Rohan Verma", "Sneha Iyer", "Vikram Rao"], n),
            "Segment": rng.choice(["Consumer", "Corporate", "Home Office"], n),
            "Order_Date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "Region": rng.choice(["East", "West", "Central", "South"], n),
            "Sales": np.round(rng.uniform(25, 950, n), 2).astype(str),
            "Quantity": rng.integers(1, 10, n).astype(float),
            "Discount": np.round(rng.choice([0.0, 0.1, 0.2, 0.3], n), 2),
        })

    # Inject realistic data quality defects
    df.loc[rng.choice(df.index, 18, replace=False), "Segment"] = rng.choice(["consumer", "CORP", "home office", "  Consumer "], 18)
    df.loc[rng.choice(df.index, 15, replace=False), "Region"] = rng.choice(["east", "WEST", "south ", "Central "], 15)
    df.loc[rng.choice(df.index, 12, replace=False), "Order_Date"] = "15/03/2024"
    df.loc[rng.choice(df.index, 4, replace=False), "Order_Date"] = "invalid_date"
    df.loc[rng.choice(df.index, 14, replace=False), "Sales"] = "$" + df["Sales"].iloc[:14].values
    df.loc[rng.choice(df.index, 10, replace=False), "Sales"] = np.nan
    df.loc[rng.choice(df.index, 10, replace=False), "Quantity"] = np.nan
    df.loc[rng.choice(df.index, 8, replace=False), "Segment"] = np.nan
    # Inject outliers
    df.loc[df.index[:3], "Sales"] = "99999.99"
    df.loc[df.index[3:5], "Quantity"] = -4
    # Inject exact duplicates
    df = pd.concat([df, df.iloc[:12]], ignore_index=True)
    df.to_csv(raw_path, index=False)
    return df


def quality_summary(df: pd.DataFrame) -> dict:
    return {
        "Row Count": len(df),
        "Column Count": df.shape[1],
        "Duplicate Rows": int(df.duplicated().sum()),
        "Total Null Cells": int(df.isnull().sum().sum()),
    }


def run_cleaning(base_dir: Path) -> None:
    raw_path = base_dir / "messy_retail_sales.csv"
    clean_path = base_dir / "cleaned_retail_sales.csv"
    report_path = base_dir / "before_after_quality_report.csv"

    raw_df = pd.read_csv(raw_path) if raw_path.exists() else create_messy_retail_dataset(raw_path)
    before_metrics = quality_summary(raw_df)

    print("=== BEFORE CLEANING: DATA QUALITY REPORT ===")
    print("Shape:", raw_df.shape)
    print("Duplicates:", before_metrics["Duplicate Rows"])
    print("Nulls per column:\n", raw_df.isnull().sum())
    print("Dtypes:\n", raw_df.dtypes)

    df = raw_df.copy()

    # 1. Remove exact duplicate rows
    dups_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Standardize categorical text fields
    seg_map = {
        "consumer": "Consumer",
        "corporate": "Corporate",
        "corp": "Corporate",
        "home office": "Home Office",
    }
    df["Segment"] = (
        df["Segment"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(seg_map)
        .fillna("Consumer")
        .astype(str)
    )
    df["Region"] = (
        df["Region"]
        .astype("string")
        .str.strip()
        .str.title()
        .fillna(df["Region"].dropna().mode()[0])
        .astype(str)
    )
    df["Order_ID"] = df["Order_ID"].astype(str).str.strip()
    df["Customer_Name"] = df["Customer_Name"].astype(str).str.strip().str.title()

    # 3. Parse dates & forward-fill invalid/missing timestamps
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], format="mixed", errors="coerce")
    df["Order_Date"] = df["Order_Date"].ffill().bfill()

    # 4. Clean currency symbols, impute missing numeric values, and handle outliers via IQR
    df["Sales"] = pd.to_numeric(
        df["Sales"].astype(str).str.replace(r"[^0-9.-]", "", regex=True), errors="coerce"
    )
    df["Sales"] = df["Sales"].fillna(df["Sales"].median())

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df.loc[df["Quantity"] <= 0, "Quantity"] = np.nan
    df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())

    df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    for col in ["Sales", "Quantity"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower = max(1 if col == "Quantity" else 0.0, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

    df["Quantity"] = df["Quantity"].round().astype(int)
    df["Sales"] = df["Sales"].round(2)

    after_metrics = quality_summary(df)
    comparison = pd.DataFrame({
        "Metric": ["Row Count", "Duplicate Rows", "Total Null Cells", "Duplicates Removed"],
        "Before": [before_metrics["Row Count"], before_metrics["Duplicate Rows"], before_metrics["Total Null Cells"], 0],
        "After": [after_metrics["Row Count"], after_metrics["Duplicate Rows"], after_metrics["Total Null Cells"], dups_removed],
    })

    print("\n=== BEFORE VS. AFTER SUMMARY TABLE ===")
    print(comparison.to_string(index=False))
    print("\n=== AFTER CLEANING DTYPES ===")
    print(df.dtypes)

    comparison.to_csv(report_path, index=False)
    df.to_csv(clean_path, index=False)
    print(f"\nSaved cleaned dataset to: {clean_path}")


if __name__ == "__main__":
    run_cleaning(Path(__file__).resolve().parent)
