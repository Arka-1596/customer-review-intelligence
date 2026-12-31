from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------
# Project paths
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

REVIEWS_FILE = BASE_DIR / "data" / "sentiment_reviews.csv"
THEMES_FILE = BASE_DIR / "data" / "theme_mentions.csv"

REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# -----------------------------------------
# Analyst-defined business impact
# -----------------------------------------

BUSINESS_IMPACT = {
    "Technical Reliability": 5,
    "Login and Registration": 5,
    "Transactions and Payments": 5,
    "Security and Access": 5,
    "Customer Support": 4,
    "Banking Features": 4,
    "Updates and Compatibility": 4,
    "Performance": 3,
    "User Experience": 3,
    "Other": 2
}

FREQUENCY_WEIGHT = 0.70
IMPACT_WEIGHT = 0.30


# -----------------------------------------
# Business recommendation framework
# -----------------------------------------

RECOMMENDATIONS = {

    "Technical Reliability": {
        "owner": "Engineering and Site Reliability",
        "recommendation": (
            "Investigate recurring server errors, "
            "service interruptions and application failures. "
            "Improve monitoring and incident response."
        ),
        "kpi": "Service availability",
        "measurement": (
            "Available service minutes / "
            "Scheduled service minutes"
        )
    },

    "Login and Registration": {
        "owner": "Digital Identity Team",
        "recommendation": (
            "Investigate authentication failures, "
            "OTP delivery and registration bottlenecks. "
            "Improve account recovery workflows."
        ),
        "kpi": "Successful login rate",
        "measurement": (
            "Successful login attempts / Total login attempts"
        )
    },

    "Transactions and Payments": {
        "owner": "Digital Payments Team",
        "recommendation": (
            "Investigate failed payments, delayed settlements, "
            "transaction visibility and reconciliation problems."
        ),
        "kpi": "Transaction success rate",
        "measurement": (
            "Successful transactions / "
            "Total attempted transactions"
        )
    },

    "Security and Access": {
        "owner": "Cybersecurity and Risk Team",
        "recommendation": (
            "Review potential false-positive access restrictions "
            "and improve security-related error communication "
            "without weakening necessary security controls."
        ),
        "kpi": "False-positive security block rate",
        "measurement": (
            "Confirmed legitimate users incorrectly blocked / "
            "Total legitimate access attempts"
        )
    },

    "Customer Support": {
        "owner": "Customer Experience Team",
        "recommendation": (
            "Improve complaint submission, ticket tracking, "
            "escalation workflows and resolution communication."
        ),
        "kpi": "Average complaint resolution time",
        "measurement": (
            "Total resolution time / Number of resolved complaints"
        )
    },

    "Banking Features": {
        "owner": "Digital Banking Product Team",
        "recommendation": (
            "Review customer-requested banking features and "
            "identify processes that can be completed digitally."
        ),
        "kpi": "Digital task completion rate",
        "measurement": (
            "Successfully completed digital tasks / "
            "Total initiated digital tasks"
        )
    },

    "Updates and Compatibility": {
        "owner": "Mobile Release Engineering",
        "recommendation": (
            "Improve regression testing, staged releases "
            "and communication around mandatory updates."
        ),
        "kpi": "Post-update incident rate",
        "measurement": (
            "Affected updated installations / "
            "Total updated installations"
        )
    },

    "Performance": {
        "owner": "Mobile Performance Engineering",
        "recommendation": (
            "Profile application startup time, "
            "API response latency and loading behaviour."
        ),
        "kpi": "95th percentile app startup time",
        "measurement": (
            "95th percentile of measured app startup durations"
        )
    },

    "User Experience": {
        "owner": "Product Design and UX",
        "recommendation": (
            "Conduct usability testing and simplify "
            "high-friction customer journeys."
        ),
        "kpi": "Task completion rate",
        "measurement": (
            "Successfully completed tasks / "
            "Total usability test tasks attempted"
        )
    },

    "Other": {
        "owner": "Customer Experience Team",
        "recommendation": (
            "Investigate remaining feedback and "
            "identify emerging customer requirements."
        ),
        "kpi": "Feedback resolution rate",
        "measurement": (
            "Resolved feedback items / "
            "Total actionable feedback items"
        )
    }
}


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def classify_priority(score, pain_count):

    if pain_count == 0:
        return "No Observed Complaint"

    if score >= 80:
        return "High"

    elif score >= 60:
        return "Medium"

    return "Low"


def main():

    print("=" * 60)
    print("SBI YONO - BUSINESS INSIGHTS AND RECOMMENDATIONS")
    print("=" * 60)

    reviews = pd.read_csv(REVIEWS_FILE)
    mentions = pd.read_csv(THEMES_FILE)

    if reviews["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs detected.")

    required_columns = [
        "review_id",
        "theme",
        "feedback_type",
        "evidence_quote"
    ]

    for column in required_columns:

        if column not in mentions.columns:
            raise ValueError(f"Missing column: {column}")

    if mentions[required_columns].isna().any().any():
        raise ValueError("Incomplete theme annotations found.")

    if set(mentions["review_id"]) != set(reviews["review_id"]):
        raise ValueError("Review coverage mismatch.")

    if mentions.duplicated(
        ["review_id", "theme", "feedback_type"]
    ).any():
        raise ValueError("Duplicate theme assignments detected.")

    total_reviews = len(reviews)

    if total_reviews == 0:
        raise ValueError("No reviews found.")

    average_rating = reviews["rating"].mean()

    # -----------------------------------------
    # 1. Calculate theme metrics
    # -----------------------------------------

    rows = []

    for theme, group in mentions.groupby("theme"):

        pain_points = group[
            group["feedback_type"] == "Pain Point"
        ]

        praise = group[
            group["feedback_type"] == "Praise"
        ]

        requests = group[
            group["feedback_type"] == "Request"
        ]

        pain_count = pain_points["review_id"].nunique()

        pain_ratings = reviews[
            reviews["review_id"].isin(
                pain_points["review_id"]
            )
        ]["rating"]

        rows.append({
            "theme": theme,
            "total_review_count": group["review_id"].nunique(),
            "pain_point_count": pain_count,
            "praise_count": praise["review_id"].nunique(),
            "request_count": requests["review_id"].nunique(),
            "pain_point_percentage": round(
                pain_count / total_reviews * 100,
                2
            ),
            "average_pain_point_rating": round(
                pain_ratings.mean(), 2
            ),
            "business_impact": BUSINESS_IMPACT.get(theme, 2)
        })

    priority_df = pd.DataFrame(rows)

    # -----------------------------------------
    # 2. Weighted priority scoring
    # -----------------------------------------

    max_pain_count = priority_df["pain_point_count"].max()

    if max_pain_count > 0:

        priority_df["frequency_score"] = (
            priority_df["pain_point_count"]
            / max_pain_count * 100
        )

    else:

        priority_df["frequency_score"] = 0

    priority_df["impact_score"] = (
        priority_df["business_impact"] / 5 * 100
    )

    priority_df["priority_score"] = (
        priority_df["frequency_score"] * FREQUENCY_WEIGHT
        +
        priority_df["impact_score"] * IMPACT_WEIGHT
    ).round(2)

    priority_df.loc[
        priority_df["pain_point_count"] == 0,
        "priority_score"
    ] = 0

    priority_df["priority"] = priority_df.apply(
        lambda row: classify_priority(
            row["priority_score"],
            row["pain_point_count"]
        ),
        axis=1
    )

    priority_df = priority_df.sort_values(
        ["priority_score", "pain_point_count"],
        ascending=False
    ).reset_index(drop=True)

    priority_df["rank"] = range(
        1, len(priority_df) + 1
    )

    priority_df.to_csv(
        TABLE_DIR / "business_priority_matrix.csv",
        index=False
    )

    print("\nCUSTOMER PAIN POINT PRIORITISATION")

    print(
        priority_df[
            [
                "rank",
                "theme",
                "pain_point_count",
                "business_impact",
                "priority_score",
                "priority"
            ]
        ].to_string(index=False)
    )

    # -----------------------------------------
    # 3. Generate action plan
    # -----------------------------------------

    action_rows = []

    for _, row in priority_df.iterrows():

        if (
            row["pain_point_count"] == 0
            and row["request_count"] == 0
        ):
            continue

        recommendation = RECOMMENDATIONS.get(
            row["theme"],
            RECOMMENDATIONS["Other"]
        )

        action_rows.append({
            "theme": row["theme"],
            "priority": row["priority"],
            "priority_score": row["priority_score"],
            "affected_reviews": row["pain_point_count"],
            "customer_requests": row["request_count"],
            "proposed_owner": recommendation["owner"],
            "recommendation": recommendation["recommendation"],
            "proposed_kpi": recommendation["kpi"],
            "kpi_measurement": recommendation["measurement"],
            "kpi_baseline": "Not available",
            "target": "Set after operational baseline measurement"
        })

    action_plan = pd.DataFrame(action_rows)

    action_plan.to_csv(
        TABLE_DIR / "business_action_plan.csv",
        index=False
    )

    # -----------------------------------------
    # 4. Executive customer feedback summary
    # -----------------------------------------

    feedback_summary = (
        mentions.groupby("feedback_type")["review_id"]
        .nunique()
        .reindex(
            ["Praise", "Pain Point", "Request", "General"],
            fill_value=0
        )
    )

    feedback_summary = feedback_summary.reset_index(
        name="unique_review_count"
    )

    feedback_summary["percentage"] = (
        feedback_summary["unique_review_count"]
        / total_reviews * 100
    ).round(2)

    feedback_summary.to_csv(
        TABLE_DIR / "executive_feedback_summary.csv",
        index=False
    )

    print("\nEXECUTIVE FEEDBACK SUMMARY")
    print(feedback_summary.to_string(index=False))

    # -----------------------------------------
    # 5. Priority score chart
    # -----------------------------------------

    priority_colors = {
        "High": "#B91C1C",
        "Medium": "#EA580C",
        "Low": "#2563EB",
        "No Observed Complaint": "#94A3B8"
    }

    plt.figure(figsize=(12, 7))

    plt.barh(
        priority_df["theme"],
        priority_df["priority_score"],
        color=[
            priority_colors[p]
            for p in priority_df["priority"]
        ]
    )

    plt.gca().invert_yaxis()

    for index, score in enumerate(
        priority_df["priority_score"]
    ):
        plt.text(
            score + 1,
            index,
            f"{score:.1f}",
            va="center"
        )

    plt.axvline(
        80,
        color="#B91C1C",
        linestyle="--",
        alpha=0.5
    )

    plt.axvline(
        60,
        color="#EA580C",
        linestyle="--",
        alpha=0.5
    )

    plt.xlim(0, 110)

    plt.title("Customer Pain Point Priority Scores")
    plt.xlabel("Weighted Priority Score (0–100)")
    plt.ylabel("Customer Experience Theme")

    save_plot("17_business_priority_scores.png")

    # -----------------------------------------
    # 6. Impact-frequency matrix
    # -----------------------------------------

    matrix_df = priority_df[
        priority_df["pain_point_count"] > 0
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = sns.color_palette(
        "tab10",
        len(matrix_df)
    )

    for color, (_, row) in zip(
        colors,
        matrix_df.iterrows()
    ):

        ax.scatter(
            row["pain_point_percentage"],
            row["business_impact"],
            s=120 + row["request_count"] * 25,
            color=color,
            alpha=0.85,
            edgecolor="white",
            label=row["theme"]
        )

    ax.axhline(
        3.5,
        linestyle="--",
        color="gray",
        alpha=0.6
    )

    ax.axvline(
        20,
        linestyle="--",
        color="gray",
        alpha=0.6
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0.5, 5.5)

    ax.set_yticks(range(1, 6))

    ax.set_title(
        "Customer Complaint Frequency vs Business Impact"
    )

    ax.set_xlabel(
        "Percentage of Reviews Mentioning the Pain Point"
    )

    ax.set_ylabel("Assumed Business Impact (1–5)")

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    save_plot("18_impact_frequency_matrix.png")

    # -----------------------------------------
    # 7. Generate executive summary report
    # -----------------------------------------

    negative_rating_count = (
        reviews["rating"] <= 2
    ).sum()

    top_priority = priority_df.iloc[0]

    report = [
        "# SBI YONO - Customer Experience Analysis",
        "",
        "## Executive Summary",
        "",
        f"- Total reviews analysed: {total_reviews}",
        f"- Average rating: {average_rating:.2f}/5",
        (
            "- Low-rated reviews: "
            f"{negative_rating_count / total_reviews * 100:.1f}%"
        ),
        "",
        "## Highest Priority Customer Concern",
        "",
        f"**{top_priority['theme']}**",
        "",
        (
            f"Reported in {top_priority['pain_point_count']} "
            f"of {total_reviews} sampled reviews."
        ),
        "",
        (
            "Weighted priority score: "
            f"{top_priority['priority_score']:.2f}/100."
        ),
        ""
    ]

    sections = {
        "Praise": "What Customers Love",
        "Pain Point": "What Annoys Customers",
        "Request": "What Customers Request"
    }

    for feedback_type, heading in sections.items():

        report.append(f"## {heading}")
        report.append("")

        subset = mentions[
            mentions["feedback_type"] == feedback_type
        ]

        top_themes = (
            subset.groupby("theme")["review_id"]
            .nunique()
            .sort_values(ascending=False)
            .head(3)
        )

        if top_themes.empty:
            report.append("No matching feedback identified.")

        for theme, count in top_themes.items():

            example = subset[
                subset["theme"] == theme
            ].sort_values("review_id").iloc[0]

            report.append(
                f"### {theme} ({count} unique reviews)"
            )

            report.append("")

            report.append(
                f"> {example['evidence_quote']}"
            )

            report.append(
                f"Source review: {example['review_id']}"
            )

            report.append("")

    report.append("## Recommended Business Actions")
    report.append("")

    for _, row in action_plan.iterrows():

        report.append(
            f"### {row['theme']} ({row['priority']})"
        )

        report.append("")

        report.append(
            f"- Proposed owner: {row['proposed_owner']}"
        )

        report.append(
            f"- Recommendation: {row['recommendation']}"
        )

        report.append(
            f"- KPI: {row['proposed_kpi']}"
        )

        report.append(
            f"- Measurement: {row['kpi_measurement']}"
        )

        report.append("")

    report.extend([
        "## Methodology and Limitations",
        "",
        "- Analysis is based on a sample of 50 Google Play reviews.",
        "- The sample is heavily skewed toward low ratings.",
        "- Themes are non-exclusive and can overlap.",
        "- Annotations are AI-assisted semantic classifications.",
        "- Business impact ratings are analyst assumptions.",
        "- Findings describe the sample, not all SBI customers.",
        "- Reported technical problems require operational verification.",
        "- KPI baselines and targets require internal operational data.",
        "- Customer quotes should be reviewed before public publication.",
        "- Proposed owners are functional roles, not confirmed SBI teams."
    ])

    report_file = REPORT_DIR / "executive_summary.md"

    report_file.write_text(
        "\\n".join(report).replace("\\n", "\n"),
        encoding="utf-8"
    )

    print("\nTOP BUSINESS RECOMMENDATIONS")

    print(
        action_plan[
            [
                "theme",
                "priority",
                "proposed_kpi"
            ]
        ].head(5).to_string(index=False)
    )

    print(f"\nExecutive report saved to:\n{report_file}")

    print("\nBUSINESS INSIGHTS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()