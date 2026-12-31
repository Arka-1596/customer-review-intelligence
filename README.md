# SBI YONO — Customer Experience Intelligence

An end-to-end customer intelligence and business analytics
project analysing public customer feedback for SBI YONO using
Python, Natural Language Processing, statistical analysis,
aspect-based feedback classification, and Power BI.

## Project Objective

Transform unstructured customer reviews into actionable
business insights by identifying customer satisfaction
drivers, operational pain points, feature requests and
potential improvement opportunities.

## Dashboard

### Executive Overview

![Executive Overview](dashboard/screenshots/executive_overview.png)

### Customer Feedback Intelligence

![Customer Feedback](dashboard/screenshots/customer_feedback.png)

### Business Strategy

![Business Strategy](dashboard/screenshots/business_strategy.png)

## Key Results

| Metric | Result |
|---|---:|
| Customer reviews analysed | 50 |
| Average rating | 1.58/5 |
| Low-rated reviews | 86% |
| NLP negative sentiment | 70% |
| Rating–NLP agreement | 78% |
| Cohen's Kappa | 0.4022 |
| Accepted theme assignments | 167 |
| Reviews containing pain points | 46 |
| Reviews containing praise | 5 |
| Reviews containing requests | 19 |

## Major Customer Pain Points

| Theme | Unique Reviews | Sample Coverage |
|---|---:|---:|
| Technical Reliability | 32 | 64% |
| Login and Registration | 20 | 40% |
| Transactions and Payments | 18 | 36% |
| Banking Features | 13 | 26% |
| Customer Support | 12 | 24% |
| Performance | 11 | 22% |
| Security and Access | 10 | 20% |
| Updates and Compatibility | 6 | 12% |
| User Experience | 6 | 12% |

Theme counts are non-exclusive because a single review
can contain multiple customer concerns.

## Analytical Pipeline

1. Customer review collection from Google Play.
2. Data cleaning, standardisation and validation.
3. Exploratory data analysis.
4. VADER-based NLP sentiment analysis.
5. Comparison of textual sentiment and rating-based labels.
6. Keyword-assisted, AI-assisted multi-label theme classification.
7. Customer pain-point prioritisation.
8. Business recommendations and KPI definition.
9. Interactive Power BI reporting.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- VADER Sentiment
- Scikit-learn
- Microsoft Power BI
- Power Query
- DAX
- Git and GitHub

## Statistical and NLP Methodology

The project analyses rating distributions, descriptive
statistics, keyword frequency and Spearman correlations.

VADER is used as an explainable baseline for sentiment
classification. Its predictions are compared against
star-rating-derived proxy labels using:

- Precision
- Recall
- F1-score
- Confusion matrix
- Cohen's Kappa
- Rating–sentiment agreement

Star ratings are proxy labels rather than manually established
sentiment ground truth. The observed 78% agreement should not
be interpreted as independently validated model accuracy.

## Business Prioritisation Framework

The customer pain-point priority score is calculated as:

Priority Score = 0.70 × Frequency Score
               + 0.30 × Impact Score

Complaint frequency is normalised relative to the most
frequently reported problem.

Business impact is assigned on an analyst-defined scale
from 1 to 5 and converted to a 0–100 scale.

| Score | Priority |
|---|---|
| 80–100 | High |
| 60–79.99 | Medium |
| Below 60 | Low |

The framework represents an illustrative analytical assessment,
not an official SBI operational risk assessment.

## Business Recommendations

| Business Area | Proposed KPI |
|---|---|
| Technical Reliability | Service availability |
| Login and Registration | Successful login rate |
| Transactions and Payments | Transaction success rate |
| Customer Support | Average complaint resolution time |
| Banking Features | Digital task completion rate |
| Performance | P95 application startup time |

Operational KPI baselines and targets require internal
business data and are not estimated from customer reviews.

## Project Structure

```text
customer-review-intelligence/
├── data/
├── src/
│   ├── clean_reviews.py
│   ├── exploratory_analysis.py
│   ├── sentiment_analysis.py
│   ├── theme_classification.py
│   └── business_insights.py
├── reports/
│   ├── figures/
│   └── tables/
├── dashboard/
│   └── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## Running the Project

Install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Provide an authorised review dataset at `data/raw_reviews.csv`
with the following columns:

- review_id
- review_date
- rating
- review_text
- source

Execute the analytical pipeline:

```powershell
python src/clean_reviews.py
python src/exploratory_analysis.py
python src/sentiment_analysis.py
python src/theme_classification.py prepare
```

Review the generated theme annotations, populate the
feedback_type and decision columns, and verify supporting
evidence against the original review text.

Continue the pipeline:

```powershell
python src/theme_classification.py summarize
python src/business_insights.py
```

The original review dataset and imported Power BI file
are not publicly distributed. Reproducing the exact case
study results requires the original dataset and annotations.

## Limitations

- The dataset contains only 50 customer reviews.
- The sample is heavily skewed toward low ratings.
- The sample is not necessarily representative of all SBI customers.
- VADER may misclassify sarcasm and mixed feedback.
- Theme annotations are AI-assisted and are not independently
  human-validated.
- Business impact scores are analyst assumptions.
- Operational issues require verification using internal data.

## Disclaimer

This independent educational portfolio project is not
affiliated with, endorsed by, or commissioned by the
State Bank of India.

## Author

**Arka Chowdhury**

B.Tech Electrical Engineering
Institute of Engineering and Management, Kolkata

Interests: Data Science, Business Analytics,
Artificial Intelligence and Machine Learning.

GitHub: https://github.com/Arka-1596