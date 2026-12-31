import re
from pathlib import Path
from datetime import datetime

import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "raw_reviews.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_reviews.csv"

REQUIRED_COLUMNS = [
    "review_id",
    "review_date",
    "rating",
    "review_text",
    "source"
]


def load_data():
    try:
        df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(INPUT_FILE, encoding="cp1252")

    return df


def clean_rating(value):
    value = str(value).strip().lower()
    value = value.replace("-", " ")

    rating_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5
    }

    match = re.fullmatch(
        r"(one|two|three|four|five|[1-5])\s*(stars?)?",
        value
    )

    if not match:
        return None

    rating = match.group(1)

    if rating.isdigit():
        return int(rating)

    return rating_map[rating]


def clean_date(value):
    value = str(value).strip()

    # Remove ordinal suffixes: 1st, 2nd, 3rd, 20th
    value = re.sub(
        r"(\d+)(st|nd|rd|th)\b",
        r"\1",
        value,
        flags=re.IGNORECASE
    )

    value = value.replace(",", "")
    value = re.sub(r"\s+", " ", value)

    date_formats = [
        "%d %B %Y",
        "%d-%b-%y",
        "%d-%b-%Y",
        "%Y-%m-%d"
    ]

    for date_format in date_formats:
        try:
            return datetime.strptime(
                value,
                date_format
            ).strftime("%Y-%m-%d")

        except ValueError:
            continue

    return None


def clean_text(value):
    value = str(value).strip()

    # Remove unnecessary spaces and line breaks
    value = re.sub(r"\s+", " ", value)

    return value


def main():
    df = load_data()

    print("=" * 50)
    print("SBI YONO - DATA CLEANING PIPELINE")
    print("=" * 50)

    print(f"\nRaw dataset shape: {df.shape}")

    df.columns = df.columns.str.strip()

    # Validate required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Keep only required columns
    df = df[REQUIRED_COLUMNS].copy()

    # Convert blank values to missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # Remove completely empty rows
    before = len(df)

    df = df.dropna(how="all")

    print(f"Empty rows removed: {before - len(df)}")

    # Validate incomplete records
    if df.isna().any().any():
        print(df[df.isna().any(axis=1)])
        raise ValueError("Incomplete review records found.")

    # Remove unnecessary spaces
    df["review_id"] = df["review_id"].str.strip()
    df["source"] = df["source"].str.strip()

    # Standardize ratings, dates and review text
    df["rating"] = df["rating"].apply(clean_rating)
    df["review_date"] = df["review_date"].apply(clean_date)
    df["review_text"] = df["review_text"].apply(clean_text)

    # Check conversion errors
    if df[["rating", "review_date"]].isna().any().any():
        raise ValueError("Invalid rating or date detected.")

    df["rating"] = df["rating"].astype(int)

    # Validate duplicate IDs and review text
    if df["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs detected.")

    if df["review_text"].str.casefold().duplicated().any():
        raise ValueError("Duplicate review texts detected.")

    # Feature engineering
    df["word_count"] = df["review_text"].apply(
        lambda text: len(text.split())
    )

    df["character_count"] = df["review_text"].str.len()

    df = df.reset_index(drop=True)

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print(f"\nCleaned dataset shape: {df.shape}")
    print(f"Total valid reviews: {len(df)}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicate IDs: {df['review_id'].duplicated().sum()}")
    print(f"Average rating: {df['rating'].mean():.2f}")

    print("\nRating distribution:")
    print(df["rating"].value_counts().sort_index())

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print(f"\nCleaned dataset saved to:\n{OUTPUT_FILE}")

    print("\nDATA CLEANING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()