from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)


# -----------------------------------------
# Project paths
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "eda_reviews.csv"
OUTPUT_FILE = BASE_DIR / "data" / "sentiment_reviews.csv"

FIGURE_DIR = BASE_DIR / "reports" / "figures"
TABLE_DIR = BASE_DIR / "reports" / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# Visualization settings
# -----------------------------------------

sns.set_theme(style="whitegrid")

LABELS = ["Negative", "Neutral", "Positive"]

PALETTE = {
    "Negative": "#B91C1C",
    "Neutral": "#EAB308",
    "Positive": "#15803D"
}


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# -----------------------------------------
# Sentiment classification
# -----------------------------------------

def classify_sentiment(score):

    if score >= 0.05:
        return "Positive"

    elif score <= -0.05:
        return "Negative"

    return "Neutral"


# -----------------------------------------
# Main pipeline
# -----------------------------------------

def main():

    print("=" * 60)
    print("SBI YONO - NLP SENTIMENT ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "review_id",
        "review_text",
        "rating",
        "rating_category"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values found in input dataset.")

    # Initialize VADER
    analyzer = SentimentIntensityAnalyzer()

    # -----------------------------------------
    # 1. Generate sentiment scores
    # -----------------------------------------

    print("\nGenerating VADER sentiment scores...")

    scores = df["review_text"].apply(
        analyzer.polarity_scores
    )

    scores_df = pd.DataFrame(scores.tolist())

    scores_df = scores_df.rename(
        columns={
            "neg": "negative_score",
            "neu": "neutral_score",
            "pos": "positive_score",
            "compound": "compound_score"
        }
    )

    df = pd.concat(
        [df.reset_index(drop=True), scores_df],
        axis=1
    )

    # -----------------------------------------
    # 2. NLP sentiment classification
    # -----------------------------------------

    df["nlp_sentiment"] = df["compound_score"].apply(
        classify_sentiment
    )

    # Compare rating-based and NLP-based labels
    df["sentiment_match"] = (
        df["rating_category"] == df["nlp_sentiment"]
    )

    total_reviews = len(df)

    sentiment_counts = (
        df["nlp_sentiment"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    print("\nNLP SENTIMENT DISTRIBUTION")
    print(sentiment_counts.to_string())

    # -----------------------------------------
    # 3. Calculate summary metrics
    # -----------------------------------------

    agreement = accuracy_score(
        df["rating_category"],
        df["nlp_sentiment"]
    )

    kappa = cohen_kappa_score(
        df["rating_category"],
        df["nlp_sentiment"],
        labels=LABELS
    )

    average_sentiment = df["compound_score"].mean()

    summary = pd.DataFrame({
        "metric": [
            "Total Reviews",
            "NLP Positive Reviews",
            "NLP Neutral Reviews",
            "NLP Negative Reviews",
            "Average Compound Score",
            "Rating-NLP Agreement Percentage",
            "Cohen Kappa",
            "Matched Reviews",
            "Mismatched Reviews"
        ],
        "value": [
            total_reviews,
            sentiment_counts["Positive"],
            sentiment_counts["Neutral"],
            sentiment_counts["Negative"],
            round(average_sentiment, 4),
            round(agreement * 100, 2),
            round(kappa, 4),
            int(df["sentiment_match"].sum()),
            int((~df["sentiment_match"]).sum())
        ]
    })

    summary.to_csv(
        TABLE_DIR / "sentiment_summary.csv",
        index=False
    )

    print("\nSENTIMENT SUMMARY")
    print(summary.to_string(index=False))

    # -----------------------------------------
    # 4. Classification report
    # -----------------------------------------

    report = classification_report(
        df["rating_category"],
        df["nlp_sentiment"],
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        TABLE_DIR / "sentiment_proxy_classification_report.csv"
    )

    print("\nRATING-BASED PROXY AGREEMENT REPORT")
    print(report_df.round(3).to_string())

    # -----------------------------------------
    # 5. NLP sentiment distribution chart
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        sentiment_counts.index,
        sentiment_counts.values,
        color=[PALETTE[label] for label in LABELS]
    )

    plt.bar_label(bars)

    plt.title("NLP Customer Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")

    save_plot("09_nlp_sentiment_distribution.png")

    # -----------------------------------------
    # 6. Compound score distribution
    # -----------------------------------------

    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="compound_score",
        bins=15,
        color="#2563EB"
    )

    plt.axvline(
        -0.05,
        color="#DC2626",
        linestyle="--",
        label="Negative threshold"
    )

    plt.axvline(
        0.05,
        color="#16A34A",
        linestyle="--",
        label="Positive threshold"
    )

    plt.title("VADER Compound Score Distribution")
    plt.xlabel("Compound Sentiment Score")
    plt.ylabel("Review Count")
    plt.xlim(-1, 1)
    plt.legend()

    save_plot("10_compound_score_distribution.png")

    # -----------------------------------------
    # 7. Confusion matrix
    # -----------------------------------------

    cm = confusion_matrix(
        df["rating_category"],
        df["nlp_sentiment"],
        labels=LABELS
    )

    cm_df = pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    )

    cm_df.to_csv(
        TABLE_DIR / "sentiment_confusion_matrix.csv"
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5
    )

    plt.title("Star Rating vs NLP Sentiment")
    plt.xlabel("NLP Sentiment")
    plt.ylabel("Rating-Based Classification")

    save_plot("11_sentiment_confusion_matrix.png")

    # -----------------------------------------
    # 8. NLP sentiment vs rating sentiment
    # -----------------------------------------

    comparison = pd.DataFrame({
        "Sentiment": LABELS,
        "Rating Based": [
            (df["rating_category"] == label).sum()
            for label in LABELS
        ],
        "NLP Based": [
            (df["nlp_sentiment"] == label).sum()
            for label in LABELS
        ]
    })

    comparison.to_csv(
        TABLE_DIR / "sentiment_comparison.csv",
        index=False
    )

    comparison_melted = comparison.melt(
        id_vars="Sentiment",
        var_name="Method",
        value_name="Review Count"
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=comparison_melted,
        x="Sentiment",
        y="Review Count",
        hue="Method",
        palette=["#64748B", "#2563EB"]
    )

    plt.title("Rating-Based vs NLP-Based Sentiment")
    plt.xlabel("Sentiment")

    save_plot("12_sentiment_comparison.png")

    # -----------------------------------------
    # 9. Rating vs compound sentiment score
    # -----------------------------------------

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="rating",
        y="compound_score",
        color="#93C5FD"
    )

    sns.stripplot(
        data=df,
        x="rating",
        y="compound_score",
        color="#0F172A",
        alpha=0.7,
        jitter=True
    )

    plt.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    plt.title("Star Rating vs VADER Compound Score")
    plt.xlabel("Star Rating")
    plt.ylabel("Compound Sentiment Score")

    save_plot("13_rating_vs_compound_score.png")

    # -----------------------------------------
    # 10. Review discrepancy analysis
    # -----------------------------------------

    mismatches = df.loc[
        ~df["sentiment_match"],
        [
            "review_id",
            "rating",
            "review_text",
            "rating_category",
            "nlp_sentiment",
            "compound_score"
        ]
    ]

    mismatches.to_csv(
        TABLE_DIR / "sentiment_mismatches.csv",
        index=False
    )

    print("\nSENTIMENT DISAGREEMENTS")

    if mismatches.empty:
        print("No disagreements found.")

    else:
        print(
            mismatches[
                [
                    "review_id",
                    "rating",
                    "rating_category",
                    "nlp_sentiment",
                    "compound_score"
                ]
            ].to_string(index=False)
        )

    # -----------------------------------------
    # 11. Export strongest sentiment reviews
    # -----------------------------------------

    positive_reviews = (
        df[df["nlp_sentiment"] == "Positive"]
        .nlargest(5, "compound_score")
    )

    negative_reviews = (
        df[df["nlp_sentiment"] == "Negative"]
        .nsmallest(5, "compound_score")
    )

    quote_columns = [
        "review_id",
        "rating",
        "review_text",
        "compound_score",
        "nlp_sentiment"
    ]

    positive_reviews[quote_columns].to_csv(
        TABLE_DIR / "top_positive_reviews.csv",
        index=False
    )

    negative_reviews[quote_columns].to_csv(
        TABLE_DIR / "top_negative_reviews.csv",
        index=False
    )

    # -----------------------------------------
    # 12. Export enriched dataset
    # -----------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print(f"\nEnriched dataset saved to:\n{OUTPUT_FILE}")

    print("\nNew figures generated: 5")
    print("New analytical tables generated: 7")

    print("\nSENTIMENT ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

