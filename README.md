# 📊 Insurance Analytics, Customer Segmentation Forecasting

An end-to-end **personal Data Science and Machine Learning project** based on
the original ForseAI insurance analytics task. The project covers data
cleaning, exploratory data analysis, feature selection, supervised machine
learning, feature importance, time-series forecasting, K-Means customer
segmentation, and an interactive Plotly/Dash dashboard.

## 🎯 Project Goals

- Clean and validate insurance customer data.
- Explore financial and insurance-related relationships.
- Build a clearly defined classification objective from claim amount.
- Compare Random Forest, Logistic Regression, and SVC.
- Identify important predictive features.
- Forecast insurance payments with ARIMA.
- Segment customers using K-Means.
- Visualize customer segments interactively.


## 🛠️ Tech Stack

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels
- Plotly
- Dash
```

## ⚙️ Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 📥 Dataset

Place the sample dataset at:

```text
data/insurance_data_sample.csv
```

The source task expects fields including:

- `Customer Name`
- `Car_id`
- `Date`
- `Gender`
- `Annual Income`
- `Price ($)`
- `Amount_paid_for_insurance`
- `Claim amount`
- `Phone`

**Privacy:** never upload real customer names, phone numbers, or other
personally identifiable information to a public repository.

## ▶️ Run the Complete Analysis

From the repository root:

```bash
python -m src.pipeline
```

Or specify another dataset:

```bash
python -m src.pipeline --data path/to/insurance_data_sample.csv
```

The pipeline generates:

```text
outputs/
├── figures/
│   ├── numeric_distributions.png
│   ├── claim_vs_insurance.png
│   ├── income_vs_insurance.png
│   └── customer_segments.png
└── reports/
    ├── feature_importance.csv
    ├── insurance_payment_forecast.csv
    ├── cluster_profiles.csv
    ├── customer_segments.csv
    └── summary.json
```

## 📈 Exploratory Data Analysis

The pipeline performs:

- Duplicate removal
- Missing-value handling
- Date conversion
- Numerical distribution analysis
- Claim vs. insurance-payment analysis
- Income vs. insurance-payment analysis
- Gender-based comparisons
- Customer-segment visualization

## 🤖 Machine Learning

Three classification models are compared:

1. Random Forest
2. Logistic Regression
3. Support Vector Classifier

The dataset is split into training and testing subsets using an 80/20 split
with a fixed random seed for reproducibility.

Evaluation includes:

- Accuracy
- Confusion matrix
- Classification report

Random Forest feature importance is also exported to:

```text
outputs/reports/feature_importance.csv
```

## ⏳ Time-Series Forecasting

The project uses ARIMA to forecast:

`Amount_paid_for_insurance`

The daily time series is resampled, interpolated where appropriate, and used
to produce a 15-step forecast.

Output:

```text
outputs/reports/insurance_payment_forecast.csv
```

## 👥 Customer Segmentation

K-Means clustering groups customers into **three segments** using:

- Annual Income
- Price ($)
- Amount Paid for Insurance

Features are standardized before clustering.

The resulting customer-level segments are saved to:

```text
outputs/reports/customer_segments.csv
```

Cluster profiles are saved to:

```text
outputs/reports/cluster_profiles.csv
```

## 📊 Interactive Dashboard

After running the pipeline:

```bash
python dashboard/app.py
```

The Dash application visualizes the customer segments using:

- Price
- Amount paid for insurance
- Cluster
- Gender
- Annual income
- Claim amount

Open the local Dash address shown in your terminal.

## 🧠 Key Skills Demonstrated

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Feature engineering
- Feature selection
- Supervised machine learning
- Model evaluation
- Feature importance
- Time-series forecasting
- Unsupervised learning
- Customer segmentation
- Data visualization
- Interactive dashboards
- Reproducible Python project structure

## 🚀 Future Improvements

- Add cross-validation and hyperparameter tuning.
- Compare additional classification models.
- Add ROC-AUC, precision, recall, and F1-score.
- Add a separate regression model for numerical claim prediction.
- Use a full sklearn preprocessing pipeline.
- Optimize ARIMA order using validation.
- Compare ARIMA with other forecasting approaches.
- Select K-Means cluster count using silhouette analysis.
- Add dashboard filters and KPI cards.
- Add automated tests and CI.
- Add model serialization and reproducible experiment tracking.

## ⚠️ Data & Modeling Notes

This repository is a portfolio implementation based on the original task. The
original task used a continuous claim amount directly as a classification
target. This version makes the classification objective explicit by converting
claim amount into a median-based binary target.

For a production insurance system, the target definition, validation strategy,
data leakage controls, fairness analysis, and business metrics would require
additional domain review.


## 📄 License

MIT License
