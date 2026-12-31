from pathlib import Path
from collections import Counter
import re

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "cleaned_reviews.csv"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# Visualization settings
sns.set_theme(style="whitegrid")

COLORS = [
    "#B91C1C",
    "#EA580C",
    "#EAB308",
    "#84CC16",
    "#15803D"
]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def main():

    print("=" * 60)
    print("SBI YONO - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="raise"
    )

    total_reviews = len(df)
    average_rating = df["rating"].mean()

    # -----------------------------------------
    # 1. Rating-based feedback classification
    # -----------------------------------------

    def classify_rating(rating):
        if rating <= 2:
            return "Negative"
        elif rating == 3:
            return "Neutral"
        else:
            return "Positive"

    df["rating_category"] = df["rating"].apply(
        classify_rating
    )

    category_counts = df["rating_category"].value_counts()

    # -----------------------------------------
    # 2. Summary statistics
    # -----------------------------------------

    summary = pd.DataFrame({
        "metric": [
            "Total Reviews",
            "Average Rating",
            "Median Rating",
            "Positive Reviews",
            "Neutral Reviews",
            "Negative Reviews",
            "Average Word Count",
            "Average Character Count",
            "Negative Review Percentage"
        ],
        "value": [
            total_reviews,
            round(average_rating, 2),
            df["rating"].median(),
            category_counts.get("Positive", 0),
            category_counts.get("Neutral", 0),
            category_counts.get("Negative", 0),
            round(df["word_count"].mean(), 2),
            round(df["character_count"].mean(), 2),
            round(
                category_counts.get("Negative", 0)
                / total_reviews * 100,
                2
            )
        ]
    })

    summary.to_csv(
        TABLE_DIR / "summary_statistics.csv",
        index=False
    )

    print("\nSUMMARY STATISTICS")
    print(summary.to_string(index=False))

    # -----------------------------------------
    # 3. Rating distribution
    # -----------------------------------------

    rating_counts = (
        df["rating"]
        .value_counts()
        .reindex(range(1, 6), fill_value=0)
    )

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        rating_counts.index,
        rating_counts.values,
        color=COLORS
    )

    plt.bar_label(bars)

    plt.title("SBI YONO - Customer Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Number of Reviews")
    plt.xticks(range(1, 6))

    save_plot("01_rating_distribution.png")

    rating_counts.rename("review_count").to_csv(
        TABLE_DIR / "rating_distribution.csv"
    )

    # -----------------------------------------
    # 4. Rating-based feedback distribution
    # -----------------------------------------

    categories = [
        "Positive",
        "Neutral",
        "Negative"
    ]

    counts = [
        category_counts.get(category, 0)
        for category in categories
    ]

    plt.figure(figsize=(7, 7))

    plt.pie(
        counts,
        labels=categories,
        colors=["#15803D", "#EAB308", "#B91C1C"],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.40}
    )

    plt.title("Rating-Based Customer Feedback")

    save_plot("02_feedback_distribution.png")

    # -----------------------------------------
    # 5. Monthly review analysis
    # -----------------------------------------

    df["review_month"] = (
        df["review_date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_analysis = (
        df.groupby("review_month")
        .agg(
            review_count=("review_id", "count"),
            average_rating=("rating", "mean")
        )
        .reset_index()
    )

    monthly_analysis["average_rating"] = (
        monthly_analysis["average_rating"].round(2)
    )

    monthly_analysis.to_csv(
        TABLE_DIR / "monthly_analysis.csv",
        index=False
    )

    plt.figure(figsize=(12, 5))

    sns.barplot(
        data=monthly_analysis,
        x="review_month",
        y="review_count",
        color="#2563EB"
    )

    plt.title("Review Volume by Observed Month")
    plt.xlabel("Month")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=45)

    save_plot("03_monthly_review_volume.png")

    # -----------------------------------------
    # 6. Average monthly rating
    # -----------------------------------------

    plt.figure(figsize=(12, 5))

    sns.scatterplot(
        data=monthly_analysis,
        x="review_month",
        y="average_rating",
        size="review_count",
        sizes=(80, 350),
        color="#0F172A"
    )

    plt.title("Average Rating by Observed Month")
    plt.xlabel("Month")
    plt.ylabel("Average Rating")
    plt.ylim(0, 5.5)
    plt.xticks(rotation=45)

    save_plot("04_monthly_average_rating.png")

    # -----------------------------------------
    # 7. Review length distribution
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="word_count",
        bins=12,
        color="#2563EB"
    )

    plt.title("Review Length Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")

    save_plot("05_review_length_distribution.png")

    # -----------------------------------------
    # 8. Rating vs review length
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="rating",
        y="word_count",
        hue="rating",
        palette=COLORS,
        legend=False
    )

    sns.stripplot(
        data=df,
        x="rating",
        y="word_count",
        color="#111827",
        alpha=0.6,
        jitter=True
    )

    plt.title("Relationship Between Rating and Review Length")
    plt.xlabel("Customer Rating")
    plt.ylabel("Number of Words")

    save_plot("06_rating_vs_review_length.png")

    length_summary = (
        df.groupby("rating")["word_count"]
        .agg(["count", "mean", "median", "std"])
        .round(2)
    )

    length_summary.to_csv(
        TABLE_DIR / "review_length_by_rating.csv"
    )

    # -----------------------------------------
    # 9. Correlation analysis
    # -----------------------------------------

    numerical_columns = [
        "rating",
        "word_count",
        "character_count"
    ]

    correlation = df[numerical_columns].corr(
        method="spearman"
    )

    correlation.to_csv(
        TABLE_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0
    )

    plt.title("Spearman Correlation Matrix")

    save_plot("07_correlation_heatmap.png")

    # -----------------------------------------
    # 10. Keyword frequency analysis
    # -----------------------------------------

    stopwords = set("""
        the a an and or of to in on for
        is it this that was were be been
        are with as at by from have has
        had i my me you your we our they
        their them he she his her its
        but if so can could would should
        do does did not no just very
        also much more many some when
        what how why which who there
        then than after before again
        really even now still only
        app sbi yono
    """.split())

    def extract_keywords(text):
        words = re.findall(
            r"\b[a-zA-Z]{3,}\b",
            str(text).lower()
        )

        return [
            word for word in words
            if word not in stopwords
        ]

    negative_reviews = df[
        df["rating_category"] == "Negative"
    ]

    keyword_counter = Counter()

    for review in negative_reviews["review_text"]:

        # Count each keyword once per review
        keyword_counter.update(
            set(extract_keywords(review))
        )

    keyword_df = pd.DataFrame(
        keyword_counter.most_common(15),
        columns=["keyword", "review_count"]
    )

    keyword_df.to_csv(
        TABLE_DIR / "negative_review_keywords.csv",
        index=False
    )

    if not keyword_df.empty:

        plt.figure(figsize=(10, 7))

        sns.barplot(
            data=keyword_df,
            x="review_count",
            y="keyword",
            color="#B91C1C"
        )

        plt.title("Most Frequent Keywords in Low-Rated Reviews")
        plt.xlabel("Number of Reviews Mentioning Keyword")
        plt.ylabel("Keyword")

        save_plot("08_negative_review_keywords.png")

    # -----------------------------------------
    # 11. Export descriptive statistics
    # -----------------------------------------

    df[numerical_columns].describe().to_csv(
        TABLE_DIR / "descriptive_statistics.csv"
    )

    # Export enriched dataset
    df.to_csv(
        BASE_DIR / "data" / "eda_reviews.csv",
        index=False
    )

    print("\nTOP KEYWORDS IN LOW-RATED REVIEWS")
    print(keyword_df.to_string(index=False))

    print("\nCORRELATION MATRIX")
    print(correlation.round(3))

    print("\nGenerated figures:")
    for file in sorted(FIGURE_DIR.glob("*.png")):
        print(f"  - {file.name}")

    print("\nGenerated tables:")
    for file in sorted(TABLE_DIR.glob("*.csv")):
        print(f"  - {file.name}")

    print("\nEDA COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()