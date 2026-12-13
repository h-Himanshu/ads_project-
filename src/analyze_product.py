"""Sentiment and topic analysis of ONE product, one category, or all reviews.

Needs a CSV that has sentiment and topic columns. Create it with:
    python src/predict_sentiment.py --csv data/review_dataset.csv --model logistic_regression
    python src/predict_topic.py --csv data/review_dataset_with_sentiment.csv
and then:
    python src/analyze_product.py --list
    python src/analyze_product.py --product "Green Pulse ANC Earbuds"
    python src/analyze_product.py --category Electronics
    python src/analyze_product.py                      # all reviews

Writes charts (PNG), tables (CSV) and example reviews to results/product_analysis/<name>/.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_loader import RATING_COLUMN, read_reviews, sentiment_from_rating

ORDER = ["negative", "neutral", "positive"]
COLORS = {"negative": "#C0392B", "neutral": "#D68910", "positive": "#2E8B57"}
MIN_REVIEWS_WARNING = 30


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:60] or "all"


def main():
    parser = argparse.ArgumentParser(description="Analyse one product, category, or everything.")
    parser.add_argument("--data", default="data/review_dataset_with_sentiment_with_topics.csv")
    parser.add_argument("--product", help="Product name (exact, or part of the name)")
    parser.add_argument("--category")
    parser.add_argument("--list", action="store_true", help="List products with their review counts")
    parser.add_argument("--sentiment-column", default=None,
                        help="Default: predicted_sentiment if present, else star-based sentiment")
    parser.add_argument("--output-dir", default="results/product_analysis")
    args = parser.parse_args()

    data = read_reviews(args.data)
    if args.list:
        counts = data.groupby(["Category", "Product"]).size().sort_values(ascending=False)
        print(counts.head(60).to_string())
        return

    if args.sentiment_column:
        column, source = args.sentiment_column, args.sentiment_column
    elif "predicted_sentiment" in data.columns:
        column, source = "predicted_sentiment", "model-predicted sentiment"
    else:
        data["sentiment"] = sentiment_from_rating(data[RATING_COLUMN])
        column, source = "sentiment", "star-rating sentiment"
    topic_column = "topic_label" if "topic_label" in data.columns else None

    name = "all_reviews"
    if args.category:
        data = data[data["Category"].astype(str).str.lower() == args.category.lower()]
        name = args.category
    if args.product:
        match = data[data["Product"].astype(str).str.contains(args.product, case=False, regex=False)]
        if match["Product"].nunique() > 1:
            print("More than one product matches:\n", match["Product"].value_counts().to_string())
            return
        data, name = match, args.product
    if data.empty:
        raise SystemExit("No reviews found for this selection. Use --list to see the products.")

    out = Path(args.output_dir) / slug(name)
    out.mkdir(parents=True, exist_ok=True)
    n = len(data)
    print(f"{name}: {n} reviews | sentiment source: {source}")
    if n < MIN_REVIEWS_WARNING:
        print(f"WARNING: fewer than {MIN_REVIEWS_WARNING} reviews - percentages are unreliable.")

    # 1) sentiment distribution
    share = data[column].value_counts(normalize=True).reindex(ORDER, fill_value=0) * 100
    plt.figure(figsize=(5, 4))
    plt.bar(ORDER, share.values, color=[COLORS[s] for s in ORDER])
    for i, v in enumerate(share.values):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha="center")
    plt.ylabel("% of reviews")
    plt.title(f"Sentiment ({n} reviews)\n{name[:50]}")
    plt.tight_layout()
    plt.savefig(out / "sentiment.png", dpi=180)
    plt.close()
    share.round(2).to_csv(out / "sentiment_share.csv", header=["percent"])

    if topic_column:
        valid = data[data[topic_column] != "No topic"]
        # 2) topic share
        topic_share = valid[topic_column].value_counts(normalize=True).mul(100).sort_values()
        plt.figure(figsize=(7, 0.5 * len(topic_share) + 2))
        topic_share.plot(kind="barh", color="#2F5496")
        plt.xlabel("% of reviews")
        plt.title("Topics discussed")
        plt.tight_layout()
        plt.savefig(out / "topics.png", dpi=180)
        plt.close()

        # 3) topic x sentiment table and heatmap
        table = pd.crosstab(valid[topic_column], valid[column]).reindex(columns=ORDER, fill_value=0)
        percent = table.div(table.sum(axis=1), axis=0).mul(100).round(1)
        percent.assign(reviews=table.sum(axis=1)).to_csv(out / "topic_sentiment.csv")
        plt.figure(figsize=(6, 0.55 * len(percent) + 2))
        sns.heatmap(percent, annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "% of topic's reviews"})
        plt.ylabel("")
        plt.title("Sentiment within each topic")
        plt.tight_layout()
        plt.savefig(out / "topic_sentiment_heatmap.png", dpi=180)
        plt.close()
        print("\nTopic x sentiment (% of each topic's reviews):")
        print(percent.assign(reviews=table.sum(axis=1)).to_string())

    # 4) example reviews, to check the model and to quote in the report
    keep = [c for c in ("Product", column, topic_column, "Product_rating", "Review") if c and c in data.columns]
    examples = (data.sort_values(column).groupby([column] + ([topic_column] if topic_column else []))
                .head(3)[keep])
    examples.to_csv(out / "example_reviews.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved charts and tables to {out}")


if __name__ == "__main__":
    main()