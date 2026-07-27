# Module 2 – Analytics Pipeline

## Project Overview

This module performs an end-to-end analytics and machine learning workflow using the Titanic dataset.

The dataset is loaded only once using:

```python
sns.load_dataset("titanic")
```

Immediately after loading, the dataset is saved as:

```
titanic.csv
```

This CSV acts as an offline fallback so the project can run without internet.

---

# Folder Structure

```
analytics/

│── 01_eda.py
│── 02_modeling.py
│── titanic.csv
│── best_pipeline.pkl
│── requirements.txt
│── README.md

└── output/
```

---

# Dataset

Source:

Seaborn Titanic Dataset

Target Variable:

```
survived
```

---

# Data Profiling

The following information is displayed.

- Dataset Shape
- Dataset Information
- Statistical Summary
- Missing Value Percentage

Missing percentages are calculated before applying any cleaning.

---

# Missing Value Handling

The following strategy was used.

### Under 5% Missing

Rows were dropped.

### Between 5% and 30%

Median imputation was used for numeric columns.

Mode imputation was used for categorical columns.

### More than 30%

Columns with very high missing values were removed because reliable imputation was not possible.

This follows the assignment threshold rule.

---

# Univariate Analysis

The following plots were created.

- Age Histogram
- Fare Histogram
- Age Box Plot
- Fare Box Plot

IQR method was used to detect outliers.

Outliers were calculated for:

- Age
- Fare

Mean, Median and Mode of Fare were also computed.

Since

Mean > Median > Mode

the Fare distribution is positively (right) skewed.

---

# Bivariate Analysis

Survival rates were calculated using Boolean masking.

The following groups were analysed.

- Survival by Sex
- Survival by Passenger Class
- Survival by Sex and Passenger Class

---

# Correlation Analysis

The correlation matrix includes exactly these columns.

- survived
- pclass
- age
- sibsp
- parch
- fare

The following derived columns were intentionally excluded.

- adult_male
- alone

A heatmap was generated using Seaborn.

The two strongest absolute correlations were identified and interpreted.

---

# Multivariate Analysis

Four visualizations were created.

## Chart 1

Survival Rate by Sex

Interpretation

Female passengers had a much higher survival rate than male passengers, indicating that gender played a major role during rescue operations.

---

## Chart 2

Survival Rate by Passenger Class

Interpretation

First-class passengers survived more frequently than passengers in lower classes, suggesting socioeconomic status influenced survival.

---

## Chart 3

Age vs Survival

Interpretation

Children generally had better survival rates than older passengers, supporting the historical evacuation priority.

---

## Chart 4

Fare by Passenger Class

Interpretation

Passengers paying higher fares were mostly in first class and generally experienced higher survival rates.

---

# Standardization

Age and Fare were standardized using StandardScaler.

The transformed columns have approximately.

Mean = 0

Standard Deviation = 1

This verification was performed only for exploratory analysis and was not reused during model training.

---

# Machine Learning

The dataset was split using Stratified Train-Test Split.

Stratification preserves the original class distribution of survived and not survived in both training and testing datasets.

---

# Preprocessing

The following preprocessing steps were applied only on the training data.

- Median Imputation
- Most Frequent Imputation
- One Hot Encoding
- Standard Scaling

A ColumnTransformer and Pipeline were used to avoid data leakage.

---

# Classification Models

The following models were trained.

- Logistic Regression
- Decision Tree
- Random Forest

Decision Tree visualization was generated using plot_tree().

---

# Model Evaluation

Each model was evaluated using.

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curve
- AUC Score

A comparison table was generated.

---

# Imbalance Handling

Three approaches were compared.

- Baseline
- class_weight="balanced"
- SMOTE

SMOTE was applied only on the training dataset to prevent data leakage.

Precision, Recall and F1 Score were compared.

---

# Hyperparameter Tuning

Random Forest was optimized using GridSearchCV.

Parameters tuned.

- n_estimators
- max_depth
- max_features

Out-of-Bag Score (OOB) was also reported.

---

# Regression Task

A Linear Regression model was built to predict Fare.

Evaluation metrics.

- MAE
- RMSE
- R²
- Adjusted R²

A residual plot was generated to inspect heteroscedasticity.

---

# Saved Pipeline

The complete preprocessing pipeline together with the trained Random Forest classifier was saved using.

```python
joblib.dump(best_pipeline,"best_pipeline.pkl")
```

The pipeline was reloaded using.

```python
joblib.load("best_pipeline.pkl")
```

Prediction on raw data confirmed that the saved pipeline works successfully.

---

# Final Recommendation

Among the evaluated classifiers, Random Forest achieved the best overall performance with high accuracy and balanced Precision, Recall, F1 Score, and ROC-AUC.

Its ability to capture complex nonlinear relationships makes it more suitable than Logistic Regression and Decision Tree for this dataset.

The complete preprocessing pipeline has been saved, allowing predictions directly from raw input without manual preprocessing.

Therefore, Random Forest is recommended as the final deployment model.

---

# Output Files

The following files are automatically generated.

- Histograms
- Box Plots
- Heatmap
- ROC Curves
- Confusion Matrices
- Decision Tree Image
- Residual Plot
- Correlation Matrix
- Model Comparison CSV
- Regression Metrics CSV
- Grid Search Results
- Sample Prediction CSV

---

# How to Run

Install packages

```
pip install -r requirements.txt
```

Run EDA

```
python 01_eda.py
```

Run Modeling

```
python 02_modeling.py
```

All generated files will be available inside the **output/** folder.