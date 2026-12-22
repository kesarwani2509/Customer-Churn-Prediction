# Customer Churn Prediction

## What is Customer Churn Prediction?

**Customer churn** (also known as customer attrition) occurs when customers stop using a company's product or service. In subscription-based industries such as telecommunications, SaaS, and streaming, acquiring a new customer is significantly more expensive than retaining an existing one.

**Customer Churn Prediction** uses historical customer data—such as demographics, contract type, tenure, billing amounts, and subscribed services—together with **machine learning classification models** to identify which customers are most likely to leave in the near future. By flagging high-risk customers early, businesses can take proactive retention actions (such as targeted offers, contract incentives, or proactive customer support) to reduce revenue loss and improve customer lifetime value.

---

## Project Overview

This project performs an end-to-end analysis and predictive modeling workflow on telecom customer data (`cc.csv`) in [Customer Churn Prediction.ipynb](Customer%20Churn%20Prediction.ipynb). It covers data cleaning, exploratory data analysis (EDA), feature encoding, multicollinearity inspection (VIF), feature scaling, 10-model benchmarking with 10-fold cross-validation, confusion matrix & ROC-AUC evaluation, and hyperparameter tuning via `RandomizedSearchCV` and `GridSearchCV`.

---

## Dataset

- **File:** `cc.csv`
- **Original Shape:** 7,043 rows × 21 columns
- **Cleaned Shape:** 7,032 rows × 20 columns (after dropping `customerID` and 11 rows with `tenure == 0` and blank `TotalCharges`)
- **Target Variable:** `Churn` (`Yes` / `No` — 1,869 churned vs. 5,163 retained)

| Category | Features |
| :--- | :--- |
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| **Account Info** | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| **Subscribed Services** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

---

## Exploratory Data Analysis & Visualizations

### 1. Missing Value Inspection
Visualizing data completeness across all columns using `missingno` before cleaning `TotalCharges`.

![Missing Values Matrix](images/missing_values_matrix.png)

### 2. Churn Distribution by Gender
Nested donut chart comparing overall churn (`26.5%` Yes vs. `73.5%` No) broken down by Male and Female customers.

![Churn Distribution by Gender](images/churn_gender_distribution.png)

### 3. Monthly & Total Charges Distributions
Customers with **higher `MonthlyCharges`** show a noticeably higher density of churn.

| Monthly Charges vs. Churn | Total Charges vs. Churn |
| :---: | :---: |
| ![Monthly Charges KDE](images/monthly_charges_kde.png) | ![Total Charges KDE](images/total_charges_kde.png) |

### 4. Feature Correlations with Churn
Correlation of encoded features with `Churn` and full pairwise correlation heatmap.

![Correlation with Churn Rate](images/correlation_with_churn.png)

![Full Correlation Heatmap](images/correlation_heatmap_all.png)

---

## Model Benchmarking & Tuning Visualizations

### 1. 10-Fold Cross-Validation Comparison
Accuracy and ROC-AUC distributions across 10 baseline classifiers using 10-fold `KFold` cross-validation.

| Cross-Validation Accuracy | Cross-Validation ROC-AUC |
| :---: | :---: |
| ![CV Accuracy Boxplot](images/cv_accuracy_boxplot.png) | ![CV ROC AUC Boxplot](images/cv_roc_auc_boxplot.png) |

### 2. Hyperparameter Exploration (KNN & Random Forest)
Evaluating test accuracy across `n_neighbors` (1–24) for KNN and `n_estimators` (1–99) for Random Forest.

| Optimal K for KNN | Optimal Trees for Random Forest |
| :---: | :---: |
| ![KNN Optimal K](images/knn_optimal_k.png) | ![Random Forest Optimal Trees](images/rf_optimal_trees.png) |

### 3. ROC-AUC Curves Comparison
Comparing ROC curves and AUC scores across probability-supporting models on the test set (`X_test`).

![ROC Curves Comparison](images/roc_curves_comparison.png)

### 4. Confusion Matrices (Selected Models)

| Voting Classifier | Logistic Regression |
| :---: | :---: |
| ![Voting Classifier Confusion Matrix](images/cm_voting_classifier.png) | ![Logistic Regression Confusion Matrix](images/cm_logistic_regression.png) |

| Gradient Boost | Random Forest |
| :---: | :---: |
| ![Gradient Boost Confusion Matrix](images/cm_gradient_boost.png) | ![Random Forest Confusion Matrix](images/cm_random_forest.png) |

---

## Model Performance Summary

### Test Set Evaluation (`eval_`)
| Model | Accuracy | Precision | Recall | F1 Score | F2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kernel SVM** | 0.7967 | **0.7012** | 0.4100 | 0.5174 | 0.4471 |
| **AdaBoost** | 0.8005 | 0.6804 | 0.4706 | 0.5564 | 0.5015 |
| **Voting Classifier** | **0.8024** | 0.6765 | 0.4920 | 0.5697 | 0.5204 |
| **Logistic Regression** | 0.8014 | 0.6740 | 0.4902 | 0.5676 | 0.5185 |
| **K-Nearest Neighbours** | 0.7896 | 0.6535 | 0.4439 | 0.5287 | 0.4743 |
| **SVM (Linear)** | 0.7929 | 0.6512 | 0.4759 | 0.5499 | 0.5030 |
| **Gradient Boost** | 0.7976 | 0.6509 | 0.5152 | **0.5751** | 0.5376 |
| **Random Forest** | 0.7664 | 0.5802 | 0.4385 | 0.4995 | 0.4610 |
| **Naive Bayes** | 0.7588 | 0.5439 | **0.5740** | 0.5585 | **0.5677** |
| **Decision Tree** | 0.6981 | 0.4362 | 0.4635 | 0.4494 | 0.4577 |

### Hyperparameter Tuning (`ROC-AUC` on Test Set)
- **AdaBoost (`RandomizedSearchCV` / `GridSearchCV`):** `0.8291`
- **Gradient Boosting (`GridSearchCV`):** `0.8262`
- **Gradient Boosting (`RandomizedSearchCV`):** `0.8036`

---

## Tech Stack

- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`, `plotly`, `missingno`
- **Statistical & ML Modeling:** `scikit-learn`, `statsmodels` (VIF), `xgboost`, `scipy`

---

## Project Structure

```text
├── Customer Churn Prediction.ipynb   # Main analysis, EDA, modeling, and tuning notebook
├── cc.csv                            # Telecom customer churn dataset
├── images/                           # Exported notebook charts and evaluation plots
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
   pip install pandas numpy matplotlib seaborn plotly missingno scikit-learn statsmodels xgboost scipy jupyter
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook "Customer Churn Prediction.ipynb"
   ```
