# Customer Churn Prediction

An exploratory data analysis (EDA) and machine learning preparation project for predicting telecom customer churn using Python, Pandas, Plotly, Seaborn, and Scikit-Learn.

---

## Overview

Customer retention is critical for subscription-based businesses. This project analyzes customer demographics, account details, subscribed services, and billing information from `cc.csv` to uncover key drivers of customer churn and prepare the dataset for predictive modeling.

---

## Dataset

- **File:** `cc.csv`
- **Original Shape:** 7,043 rows × 21 columns
- **Cleaned Shape:** 7,032 rows × 20 columns (after removing `customerID` and 11 records with `tenure == 0` and blank `TotalCharges`)
- **Target Variable:** `Churn` (`Yes` / `No` — 1,869 churned vs. 5,163 retained)

### Feature Categories
| Category | Columns |
| :--- | :--- |
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| **Account Info** | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| **Subscribed Services** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

---

## Project Workflow

1. **Data Loading & Cleaning**
   - Inspected missing values using `missingno` and `pandas`.
   - Dropped the non-predictive `customerID` column.
   - Converted `TotalCharges` to numeric and removed 11 rows with `tenure == 0` where `TotalCharges` contained blank spaces.
   - Mapped `SeniorCitizen` values (`0`/`1` → `No`/`Yes`) for clearer visualization.

2. **Exploratory Data Analysis (EDA)**
   - **Churn Distribution:** Interactive donut and nested gender-breakdown charts.
   - **Service & Contract Analysis:** Grouped histograms comparing churn across `Contract`, `PaymentMethod`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PhoneService`, `PaperlessBilling`, `Partner`, and `Dependents`.
   - **Financial & Tenure Insights:** KDE density plots for `MonthlyCharges` and `TotalCharges` (showing higher monthly charges correlate with higher churn) and a box plot for `tenure` vs. `Churn`.

3. **Feature Encoding & Correlation Analysis**
   - Applied `LabelEncoder` to binary categorical features (6 columns encoded).
   - Generated correlation bar charts and triangular `seaborn` heatmaps to examine feature relationships with `Churn`.

---

## Tech Stack

- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`, `plotly`, `missingno`
- **Machine Learning (Imports Configured):** `scikit-learn`, `xgboost`

---

## Project Structure

```text
├── Customer Churn Prediction.ipynb   # Main analysis, EDA, and preprocessing notebook
├── cc.csv                            # Telecom customer churn dataset
└── README.md                         # Project documentation
```

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "<your-repo-folder>"
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn plotly missingno scikit-learn xgboost jupyter
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook "Customer Churn Prediction.ipynb"
   ```

---

## Future Work

- Encode remaining multi-class categorical features (e.g., one-hot encoding) and scale numerical features (`StandardScaler`).
- Train, tune, and benchmark classification models already imported in the notebook (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, SVM, KNN, Decision Tree, Naive Bayes, MLP, and Voting Classifier).
- Evaluate models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.
