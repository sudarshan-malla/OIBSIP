from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

sns.set_theme(style="whitegrid")


def load_or_create_transactions(base_dir: Path) -> pd.DataFrame:
    candidates = [
        base_dir / "Sample - Superstore.csv",
        base_dir / "superstore.csv",
        base_dir / "Superstore.csv",
        base_dir / "online_retail.csv",
    ]
    found = [p for p in candidates if p.exists()]

    if found:
        file_path = found[0]
        try:
            raw = pd.read_csv(file_path, encoding="utf-8")
        except UnicodeDecodeError:
            raw = pd.read_csv(file_path, encoding="latin1")
        raw.columns = [c.strip() for c in raw.columns]

        # Map Superstore schema if present
        if {"Customer ID", "Order ID", "Order Date", "Sales"}.issubset(raw.columns):
            tx = raw[["Customer ID", "Order ID", "Order Date", "Sales"]].rename(
                columns={
                    "Customer ID": "CustomerID",
                    "Order ID": "InvoiceNo",
                    "Order Date": "InvoiceDate",
                    "Sales": "TotalSpend",
                }
            )
        # Map UCI Online Retail schema if present
        elif {"CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"}.issubset(raw.columns):
            tx = raw.dropna(subset=["CustomerID"]).copy()
            tx = tx[(tx["Quantity"] > 0) & (tx["UnitPrice"] > 0)]
            tx["TotalSpend"] = tx["Quantity"] * tx["UnitPrice"]
            tx = tx[["CustomerID", "InvoiceNo", "InvoiceDate", "TotalSpend"]]
        else:
            raise ValueError(f"Unsupported columns in {file_path.name}: {list(raw.columns)}")

        source_label = file_path.name
    else:
        rng = np.random.default_rng(42)
        n = 2000
        tx = pd.DataFrame({
            "CustomerID": [f"CUST-{i}" for i in rng.integers(1001, 1251, size=n)],
            "InvoiceNo": [f"ORD-{10000 + i}" for i in range(n)],
            "InvoiceDate": pd.to_datetime("2025-01-01") + pd.to_timedelta(
                rng.integers(0, 365, size=n), unit="D"
            ),
            "TotalSpend": np.round(rng.lognormal(mean=4.6, sigma=0.85, size=n), 2),
        })
        sample_path = base_dir / "retail_transactions_sample.csv"
        tx.to_csv(sample_path, index=False)
        source_label = sample_path.name

    tx = tx.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate", "TotalSpend"]).copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"], errors="coerce")
    tx = tx.dropna(subset=["InvoiceDate"])
    tx = tx[tx["TotalSpend"] > 0]
    print(f"Loaded {len(tx)} valid transaction rows from: {source_label}")
    return tx


def run_segmentation(base_dir: Path, optimal_k: int = 4) -> pd.DataFrame:
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    tx = load_or_create_transactions(base_dir)
    snapshot_date = tx["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = tx.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalSpend", "sum"),
    )
    rfm["Avg_Order_Value"] = rfm["Monetary"] / rfm["Frequency"].replace(0, 1)

    print("\n--- Customer Behavioral Summary (RFM) ---")
    print(rfm.describe().round(2))
    rfm.describe().round(2).to_csv(out_dir / "rfm_descriptive_stats.csv")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    # 1. Elbow Method
    inertias = []
    k_values = list(range(2, 9))
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig_elbow, ax_elbow = plt.subplots(figsize=(7, 4.5))
    ax_elbow.plot(k_values, inertias, marker="o", color="#1f77b4")
    ax_elbow.axvline(optimal_k, color="red", linestyle="--", label=f"Chosen K = {optimal_k}")
    ax_elbow.set_title("Elbow Method for Optimal Cluster Count (K)")
    ax_elbow.set_xlabel("Number of Clusters (K)")
    ax_elbow.set_ylabel("Inertia (Within-Cluster SSE)")
    ax_elbow.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "01_elbow_method.png", dpi=150)
    plt.close(fig_elbow)

    # 2. Fit K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    cluster_profile = rfm.groupby("Cluster").agg(
        Customer_Count=("Recency", "count"),
        Mean_Recency=("Recency", "mean"),
        Mean_Frequency=("Frequency", "mean"),
        Mean_Monetary=("Monetary", "mean"),
        Mean_AOV=("Avg_Order_Value", "mean"),
    ).round(2)
    print("\n--- Cluster Profiles ---")
    print(cluster_profile)
    cluster_profile.to_csv(out_dir / "cluster_profiles.csv")
    rfm.to_csv(out_dir / "segmented_customers.csv")

    # 3. Cluster Scatter Plots & Customer Count Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.scatterplot(
        data=rfm, x="Recency", y="Monetary", hue="Cluster", palette="tab10", alpha=0.8, ax=axes[0]
    )
    axes[0].set_title("Clusters: Recency vs. Monetary")

    sns.scatterplot(
        data=rfm, x="Frequency", y="Monetary", hue="Cluster", palette="tab10", alpha=0.8, ax=axes[1]
    )
    axes[1].set_title("Clusters: Frequency vs. Monetary")

    counts = rfm["Cluster"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, palette="tab10", ax=axes[2])
    axes[2].set_title("Customer Count per Cluster")
    axes[2].set_xlabel("Cluster ID")
    axes[2].set_ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(out_dir / "02_cluster_visualizations.png", dpi=150)
    plt.close(fig)

    print(f"\nSegmentation complete. Files saved in: {out_dir}")
    return rfm


if __name__ == "__main__":
    run_segmentation(Path(__file__).resolve().parent)