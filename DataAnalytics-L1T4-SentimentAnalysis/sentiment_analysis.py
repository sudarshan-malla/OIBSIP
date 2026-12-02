from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_theme(style="whitegrid")

STOPWORDS = {
    "the", "is", "in", "at", "of", "on", "and", "a", "an", "to", "for", "it",
    "this", "that", "with", "as", "was", "were", "be", "are", "but", "or",
    "from", "by", "about", "into", "through", "during", "before", "after",
    "above", "below", "up", "down", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "can", "will", "just"
}


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


def load_or_create_reviews(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        positive_reviews = [
            "Absolutely love this product, fast delivery and great build quality!",
            "Exceeded my expectations, super easy to set up and works flawlessly.",
            "Best purchase I made this year, great value for the price.",
            "Customer support was responsive and resolved my issue immediately.",
            "Sleek design, reliable battery life, and smooth performance every day.",
            "Highly recommend this to anyone looking for durable office gear.",
        ]
        negative_reviews = [
            "Stopped working after two days, complete waste of money.",
            "Terrible build quality and arrived with missing accessories.",
            "Very slow performance and overheats within ten minutes of use.",
            "Disappointed with the packaging and unhelpful return process.",
            "Not worth the price at all, feels cheap and breaks easily.",
            "Worst experience ordering online, delayed shipping and broken item.",
        ]
        neutral_reviews = [
            "It works as described, nothing extraordinary for the price point.",
            "Average quality, gets the basic daily tasks done without issues.",
            "Delivery took a week, product is decent though instructions are brief.",
            "Fairly standard item, matches the photos on the listing.",
            "Okay for light usage, might look for something faster next time.",
            "Neither impressed nor disappointed, serves its basic purpose.",
        ]
        rng = np.random.default_rng(42)
        rows = []
        for _ in range(120):
            rows.append((rng.choice(positive_reviews), "positive"))
            rows.append((rng.choice(negative_reviews), "negative"))
            rows.append((rng.choice(neutral_reviews), "neutral"))
        df = pd.DataFrame(rows, columns=["text", "sentiment"])
        df.to_csv(csv_path, index=False)
    return df.dropna(subset=["text", "sentiment"]).copy()


def run_sentiment_analysis(base_dir: Path) -> None:
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_or_create_reviews(base_dir / "customer_reviews.csv")
    print("Dataset shape:", df.shape)
    print("\nClass Distribution (Counts):\n", df["sentiment"].value_counts())
    print("\nClass Distribution (%):\n", (df["sentiment"].value_counts(normalize=True) * 100).round(2))

    # Plot sentiment distribution
    fig, ax = plt.subplots(figsize=(6.5, 4))
    order = df["sentiment"].value_counts().index
    sns.countplot(data=df, x="sentiment", order=order, hue="sentiment", palette="Set2", legend=False, ax=ax)
    ax.set_title("Customer Review Sentiment Distribution")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "01_sentiment_distribution.png", dpi=150)
    plt.close(fig)

    df["clean_text"] = df["text"].apply(preprocess_text)

    # Top terms per sentiment class visual (alternative to external wordcloud dependency)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, label in enumerate(["positive", "negative", "neutral"]):
        subset_words = " ".join(df[df["sentiment"] == label]["clean_text"]).split()
        top_terms = pd.Series(subset_words).value_counts().head(8)
        sns.barplot(x=top_terms.values, y=top_terms.index, ax=axes[idx], color="#2a9d8f")
        axes[idx].set_title(f"Top Keywords: {label.title()}")
        axes[idx].set_xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_dir / "02_top_keywords_by_sentiment.png", dpi=150)
    plt.close(fig)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    summary_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels_sorted = sorted(df["sentiment"].unique())

    for idx, (name, model) in enumerate(models.items()):
        model.fit(X_train_tfidf, y_train)
        preds = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        summary_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Macro_Precision": round(report["macro avg"]["precision"], 4),
            "Macro_Recall": round(report["macro avg"]["recall"], 4),
            "Macro_F1": round(report["macro avg"]["f1-score"], 4),
        })

        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, zero_division=0))

        cm = confusion_matrix(y_test, preds, labels=labels_sorted)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_sorted, yticklabels=labels_sorted, ax=axes[idx])
        axes[idx].set_title(f"Confusion Matrix: {name}")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

        # Error analysis (up to 5 misclassified examples)
        err_mask = (y_test != preds)
        err_df = df.loc[X_test.index[err_mask], ["text", "sentiment"]].copy()
        err_df["predicted"] = preds[err_mask]
        print("Misclassified examples (up to 5):")
        if len(err_df) > 0:
            print(err_df.head(5).to_string(index=False))
        else:
            print("None on this split.")

    plt.tight_layout()
    plt.savefig(out_dir / "03_confusion_matrices.png", dpi=150)
    plt.close(fig)

    metrics_df = pd.DataFrame(summary_rows)
    metrics_df.to_csv(out_dir / "model_comparison_metrics.csv", index=False)
    print("\nModel Comparison Summary:\n", metrics_df.to_string(index=False))


if __name__ == "__main__":
    run_sentiment_analysis(Path(__file__).resolve().parent)
