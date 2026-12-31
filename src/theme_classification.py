import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------
# Project paths
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "sentiment_reviews.csv"
ANNOTATION_FILE = BASE_DIR / "data" / "theme_annotations.csv"

FIGURE_DIR = BASE_DIR / "reports" / "figures"
TABLE_DIR = BASE_DIR / "reports" / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# -----------------------------------------
# Theme definitions
# -----------------------------------------

THEMES = {
    "Technical Reliability": [
        r"\berrors?\b",
        r"\btechnical\b",
        r"\bcrash\w*\b",
        r"\bservers?\b",
        r"\bbugs?\b",
        r"\bdowntime\b",
        r"\bnot working\b",
        r"\bunavailable\b"
    ],

    "Login and Registration": [
        r"\blog[\s-]?in\b",
        r"\bsign[\s-]?in\b",
        r"\bregister\w*\b",
        r"\bregistration\b",
        r"\botp\b",
        r"\bmpin\b",
        r"\bpassword\b",
        r"\bcredentials?\b"
    ],

    "Transactions and Payments": [
        r"\btransactions?\b",
        r"\bpayments?\b",
        r"\bpay\b",
        r"\btransfers?\b",
        r"\bupi\b",
        r"\brefund\w*\b",
        r"\bbeneficiar\w*\b",
        r"\bdebited\b"
    ],

    "Customer Support": [
        r"\bcustomer service\b",
        r"\bcustomer care\b",
        r"\bsupport\b",
        r"\bcomplaints?\b",
        r"\bhelpline\b",
        r"\bfeedback\b",
        r"\bbranch\b"
    ],

    "User Experience": [
        r"\binterface\b",
        r"\bui\b",
        r"\bnavigation\b",
        r"\buser friendly\b",
        r"\buser-friendly\b",
        r"\beasy to use\b",
        r"\bcomplicated\b",
        r"\bconfusing\b",
        r"\busability\b"
    ],

    "Updates and Compatibility": [
        r"\bupdat\w*\b",
        r"\bversions?\b",
        r"\binstall\w*\b",
        r"\breinstall\w*\b",
        r"\bcompatib\w*\b",
        r"\bandroid\b",
        r"\bios\b"
    ],

    "Security and Access": [
        r"\bsecur\w*\b",
        r"\bsuspicious\b",
        r"\bblock\w*\b",
        r"\bfraud\b",
        r"\bfingerprint\b",
        r"\bbiometric\w*\b",
        r"\bverification\b",
        r"\baccess denied\b"
    ],

    "Performance": [
        r"\bslow\b",
        r"\bloading\b",
        r"\blag\w*\b",
        r"\bhang\w*\b",
        r"\bfreez\w*\b",
        r"\bspeed\b",
        r"\bperformance\b"
    ],

    "Banking Features": [
        r"\bbalance\b",
        r"\bstatements?\b",
        r"\bloans?\b",
        r"\bdeposits?\b",
        r"\binsurance\b",
        r"\bcredit cards?\b",
        r"\bdebit cards?\b",
        r"\bpassbook\b",
        r"\bnet[\s-]?banking\b"
    ]
}


VALID_THEMES = list(THEMES.keys()) + ["Other"]

FEEDBACK_TYPES = [
    "Praise",
    "Pain Point",
    "Request",
    "General"
]

FEEDBACK_COLORS = [
    "#15803D",
    "#B91C1C",
    "#EAB308",
    "#64748B"
]


def load_data():

    df = pd.read_csv(DATA_FILE)

    if df["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs detected.")

    return df


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def normalize_text(text):

    return re.sub(r"\s+", " ", str(text)).strip()


# -----------------------------------------
# Identify candidate themes
# -----------------------------------------

def detect_themes(text):

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    matches = {}

    for theme, patterns in THEMES.items():

        for sentence in sentences:

            matched = any(
                re.search(
                    pattern,
                    sentence,
                    flags=re.IGNORECASE
                )
                for pattern in patterns
            )

            if matched:

                matches[theme] = sentence.strip()
                break

    return matches


# -----------------------------------------
# Stage A: Generate annotation file
# -----------------------------------------

def prepare_annotations():

    if ANNOTATION_FILE.exists():

        print("Annotation file already exists.")
        print("Existing file preserved to prevent data loss.")
        return

    df = load_data()

    rows = []

    for _, review in df.iterrows():

        text = normalize_text(review["review_text"])

        detected = detect_themes(text)

        if not detected:
            detected = {"Other": text}

        for theme, evidence in detected.items():

            rows.append({
                "review_id": review["review_id"],
                "rating": review["rating"],
                "nlp_sentiment": review["nlp_sentiment"],
                "theme": theme,
                "feedback_type": "",
                "decision": "",
                "evidence_quote": evidence,
                "review_text": text
            })

    annotations = pd.DataFrame(rows)

    annotations.to_csv(
        ANNOTATION_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 60)
    print("THEME ANNOTATION FILE GENERATED")
    print("=" * 60)

    print(f"\nTotal reviews: {len(df)}")
    print(f"Candidate theme assignments: {len(annotations)}")

    print("\nSuggested theme counts:")
    print(
        annotations["theme"]
        .value_counts()
        .to_string()
    )

    print(f"\nAnnotation file:\n{ANNOTATION_FILE}")

    print("\nManual verification is required.")


# -----------------------------------------
# Stage B: Validate annotations
# -----------------------------------------

def validate_annotations(df, annotations):

    required = [
        "review_id",
        "theme",
        "feedback_type",
        "decision",
        "evidence_quote"
    ]

    for column in required:

        if column not in annotations.columns:

            raise ValueError(
                f"Missing annotation column: {column}"
            )

        annotations[column] = (
            annotations[column].str.strip()
        )

    annotations["decision"] = (
        annotations["decision"].str.lower()
    )

    invalid_decisions = annotations[
        ~annotations["decision"].isin(["keep", "reject"])
    ]

    if not invalid_decisions.empty:

        raise ValueError(
            "Every annotation row must be marked "
            "Keep or Reject."
        )

    valid_ids = set(df["review_id"])

    unknown_ids = set(
        annotations["review_id"]
    ) - valid_ids

    if unknown_ids:

        raise ValueError(
            f"Unknown review IDs: {unknown_ids}"
        )

    accepted = annotations[
        annotations["decision"] == "keep"
    ].copy()

    if not accepted["theme"].isin(VALID_THEMES).all():

        raise ValueError("Invalid theme detected.")

    if not accepted["feedback_type"].isin(
        FEEDBACK_TYPES
    ).all():

        raise ValueError(
            "Invalid or missing feedback type."
        )

    missing_reviews = valid_ids - set(
        accepted["review_id"]
    )

    if missing_reviews:

        raise ValueError(
            "Reviews missing verified annotations: "
            f"{sorted(missing_reviews)}"
        )

    review_text_map = df.set_index(
        "review_id"
    )["review_text"].to_dict()

    for _, row in accepted.iterrows():

        original = normalize_text(
            review_text_map[row["review_id"]]
        )

        evidence = normalize_text(
            row["evidence_quote"]
        )

        if not evidence or evidence not in original:

            raise ValueError(
                "Evidence quote must appear in the "
                f"original review: {row['review_id']}"
            )

    key_columns = [
        "review_id",
        "theme",
        "feedback_type"
    ]

    if accepted.duplicated(key_columns).any():

        raise ValueError(
            "Duplicate review-theme-feedback assignments."
        )

    return accepted


# -----------------------------------------
# Stage C: Generate theme analysis
# -----------------------------------------

def summarize_annotations():

    df = load_data()

    try:

        annotations = pd.read_csv(
            ANNOTATION_FILE,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        annotations = pd.read_csv(
            ANNOTATION_FILE,
            dtype=str,
            keep_default_na=False,
            encoding="cp1252"
        )

    accepted = validate_annotations(
        df,
        annotations
    )

    total_reviews = len(df)

    # Reattach original source information
    mentions = accepted[
        [
            "review_id",
            "theme",
            "feedback_type",
            "evidence_quote"
        ]
    ].merge(
        df,
        on="review_id",
        how="left",
        validate="many_to_one"
    )

    # Theme frequency
    theme_summary = (
        mentions.groupby("theme")["review_id"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="review_count")
    )

    theme_summary["percentage_of_reviews"] = (
        theme_summary["review_count"]
        / total_reviews * 100
    ).round(2)

    theme_summary.to_csv(
        TABLE_DIR / "theme_frequency.csv",
        index=False
    )

    # Theme and feedback breakdown
    feedback_breakdown = (
        mentions.groupby(
            ["theme", "feedback_type"]
        )["review_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(
            columns=FEEDBACK_TYPES,
            fill_value=0
        )
    )

    feedback_breakdown.to_csv(
        TABLE_DIR / "theme_feedback_breakdown.csv"
    )

    # Overall feedback type distribution
    feedback_summary = (
        mentions.groupby("feedback_type")["review_id"]
        .nunique()
        .reindex(FEEDBACK_TYPES, fill_value=0)
        .reset_index(name="review_count")
    )

    feedback_summary["percentage_of_reviews"] = (
        feedback_summary["review_count"]
        / total_reviews * 100
    ).round(2)

    feedback_summary.to_csv(
        TABLE_DIR / "feedback_type_summary.csv",
        index=False
    )

    # Supporting customer quote examples
    quote_examples = (
        mentions.sort_values("review_id")
        .groupby(["theme", "feedback_type"])
        .head(2)
    )

    quote_examples[
        [
            "review_id",
            "theme",
            "feedback_type",
            "evidence_quote"
        ]
    ].to_csv(
        TABLE_DIR / "theme_quote_examples.csv",
        index=False
    )

    # Export complete aspect-level dataset
    mentions.to_csv(
        BASE_DIR / "data" / "theme_mentions.csv",
        index=False,
        encoding="utf-8"
    )

    # -----------------------------------------
    # Visualization 1: Theme frequency
    # -----------------------------------------

    plt.figure(figsize=(11, 7))

    ax = sns.barplot(
        data=theme_summary,
        x="review_count",
        y="theme",
        color="#2563EB"
    )

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    plt.xlim(0, total_reviews + 5)

    plt.title("Customer Feedback Themes")
    plt.xlabel("Number of Unique Reviews")
    plt.ylabel("Theme")

    save_plot("14_theme_frequency.png")

    # -----------------------------------------
    # Visualization 2: Feedback by theme
    # -----------------------------------------

    feedback_breakdown.plot(
        kind="barh",
        figsize=(12, 8),
        color=FEEDBACK_COLORS
    )

    plt.title("Customer Feedback Type by Theme")
    plt.xlabel("Number of Unique Reviews")
    plt.ylabel("Theme")
    plt.legend(title="Feedback Type")

    save_plot("15_theme_feedback_breakdown.png")

    # -----------------------------------------
    # Visualization 3: Customer feedback
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    plt.bar(
        feedback_summary["feedback_type"],
        feedback_summary["review_count"],
        color=FEEDBACK_COLORS
    )

    plt.title("Customer Praise, Pain Points and Requests")
    plt.xlabel("Feedback Type")
    plt.ylabel("Number of Unique Reviews")

    save_plot("16_feedback_type_distribution.png")

    # Terminal output
    print("=" * 60)
    print("SBI YONO - VERIFIED THEME ANALYSIS")
    print("=" * 60)

    print(f"\nTotal reviews: {total_reviews}")

    print(
        "Verified reviews:",
        mentions["review_id"].nunique()
    )

    print(f"Verified theme assignments: {len(mentions)}")

    print("\nTHEME FREQUENCY")
    print(theme_summary.to_string(index=False))

    print("\nFEEDBACK TYPE SUMMARY")
    print(feedback_summary.to_string(index=False))

    print("\nTHEME FEEDBACK BREAKDOWN")
    print(feedback_breakdown.to_string())

    print("\nTHEME ANALYSIS COMPLETED SUCCESSFULLY")


# -----------------------------------------
# Command-line interface
# -----------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["prepare", "summarize"]
    )

    args = parser.parse_args()

    if args.mode == "prepare":

        prepare_annotations()

    elif args.mode == "summarize":

        summarize_annotations()