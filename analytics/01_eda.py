import os
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("output", exist_ok=True)

# ==========================================================
# LOAD DATASET (LOAD ONLY ONCE)
# ==========================================================

print("=" * 70)
print("LOADING TITANIC DATASET")
print("=" * 70)

df = sns.load_dataset("titanic")

print("Dataset Loaded Successfully.")

# ==========================================================
# SAVE OFFLINE COPY
# ==========================================================

df.to_csv("titanic.csv", index=False)

print("\nOffline CSV saved as titanic.csv")

# ==========================================================
# DATA PROFILING
# ==========================================================

print("\n" + "=" * 70)
print("DATA INFORMATION")
print("=" * 70)

print(df.info())

print("\n" + "=" * 70)
print("DATA DESCRIPTION")
print("=" * 70)

print(df.describe(include="all"))

print("\n" + "=" * 70)
print("DATA SHAPE")
print("=" * 70)

print(df.shape)

# ==========================================================
# MISSING VALUE PERCENTAGE
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUE PERCENTAGES")
print("=" * 70)

missing_percent = (df.isnull().sum() / len(df)) * 100
missing_percent = missing_percent[missing_percent > 0].sort_values(ascending=False)

missing_df = pd.DataFrame({
    "Column": missing_percent.index,
    "Missing (%)": missing_percent.values.round(2)
})

print(missing_df)

missing_df.to_csv(
    "output/missing_percentage.csv",
    index=False
)

# ==========================================================
# CLEANING BASED ON THRESHOLD RULE
# ==========================================================

print("\n" + "=" * 70)
print("HANDLING MISSING VALUES")
print("=" * 70)

for column in missing_percent.index:

    percent = missing_percent[column]

    print(f"\nColumn : {column}")
    print(f"Missing : {percent:.2f}%")

    # ------------------------------------------------------
    # Less than 5%  -> Drop Rows
    # ------------------------------------------------------

    if percent < 5:

        before = len(df)

        df = df[df[column].notna()]

        after = len(df)

        print("Strategy : Drop rows (<5%)")
        print(f"Rows Removed : {before - after}")

    # ------------------------------------------------------
    # Between 5% and 30%
    # ------------------------------------------------------

    elif percent <= 30:

        if df[column].dtype == "object":

            mode_value = df[column].mode()[0]

            df[column].fillna(
                mode_value,
                inplace=True
            )

            print("Strategy : Mode Imputation")

        else:

            median_value = df[column].median()

            df[column].fillna(
                median_value,
                inplace=True
            )

            print("Strategy : Median Imputation")

    # ------------------------------------------------------
    # Above 30%
    # ------------------------------------------------------

    else:

        if df[column].dtype == "object":

            df[column] = df[column].fillna("Missing")

            print("Strategy : Encoded Missing Category")

        else:

            df.drop(columns=[column], inplace=True)

            print("Strategy : Column Dropped (>30%)")

# ==========================================================
# VERIFY CLEANED DATA
# ==========================================================

print("\n" + "=" * 70)
print("AFTER CLEANING")
print("=" * 70)

print(df.isnull().sum())

print("\nDataset Shape After Cleaning")

print(df.shape)

# Save cleaned dataset for modeling

df.to_csv(
    "titanic.csv",
    index=False
)

print("\nCleaned Titanic dataset saved.")

# ==========================================================
# UNIVARIATE ANALYSIS
# ==========================================================

print("\n" + "=" * 70)
print("UNIVARIATE ANALYSIS")
print("=" * 70)

# -----------------------------
# Histogram - Age
# -----------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("output/hist_age.png")
plt.close()

# -----------------------------
# Box Plot - Age
# -----------------------------

plt.figure(figsize=(6,5))
sns.boxplot(y=df["age"])
plt.title("Age Box Plot")
plt.tight_layout()
plt.savefig("output/box_age.png")
plt.close()

# -----------------------------
# Histogram - Fare
# -----------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["fare"], bins=20, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("output/hist_fare.png")
plt.close()

# -----------------------------
# Box Plot - Fare
# -----------------------------

plt.figure(figsize=(6,5))
sns.boxplot(y=df["fare"])
plt.title("Fare Box Plot")
plt.tight_layout()
plt.savefig("output/box_fare.png")
plt.close()

print("Histogram and Boxplots Saved.")

# ==========================================================
# IQR OUTLIER DETECTION
# ==========================================================

print("\n" + "=" * 70)
print("IQR OUTLIER ANALYSIS")
print("=" * 70)

def outlier_count(column):

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - (1.5 * IQR)
    upper = Q3 + (1.5 * IQR)

    count = df[
        (df[column] < lower) |
        (df[column] > upper)
    ].shape[0]

    return count

age_outliers = outlier_count("age")
fare_outliers = outlier_count("fare")

print(f"Age Outliers  : {age_outliers}")
print(f"Fare Outliers : {fare_outliers}")

# ==========================================================
# MEAN MEDIAN MODE
# ==========================================================

print("\n" + "=" * 70)
print("FARE STATISTICS")
print("=" * 70)

fare_mean = df["fare"].mean()
fare_median = df["fare"].median()
fare_mode = df["fare"].mode()[0]

print("Mean   :", round(fare_mean,2))
print("Median :", round(fare_median,2))
print("Mode   :", round(fare_mode,2))

# ==========================================================
# SKEWNESS
# ==========================================================

print("\n" + "=" * 70)
print("FARE DISTRIBUTION")
print("=" * 70)

if fare_mean > fare_median > fare_mode:

    skewness = "Right Skewed"

elif fare_mean < fare_median < fare_mode:

    skewness = "Left Skewed"

else:

    skewness = "Approximately Symmetric"

print("Distribution :", skewness)

# ==========================================================
# BIVARIATE ANALYSIS
# ==========================================================

print("\n" + "=" * 70)
print("SURVIVAL RATE ANALYSIS")
print("=" * 70)

# ---------------------------------------------------------
# Survival Rate by Sex
# ---------------------------------------------------------

print("\nSurvival Rate by Sex")

for gender in df["sex"].unique():

    total = len(df[df["sex"] == gender])

    survived = len(
        df[
            (df["sex"] == gender) &
            (df["survived"] == 1)
        ]
    )

    rate = (survived / total) * 100

    print(f"{gender:<8} : {rate:.2f}%")

# ---------------------------------------------------------
# Survival Rate by Passenger Class
# ---------------------------------------------------------

print("\nSurvival Rate by Passenger Class")

for pclass in sorted(df["pclass"].unique()):

    total = len(df[df["pclass"] == pclass])

    survived = len(
        df[
            (df["pclass"] == pclass) &
            (df["survived"] == 1)
        ]
    )

    rate = (survived / total) * 100

    print(f"Class {pclass} : {rate:.2f}%")

# ---------------------------------------------------------
# Survival by Sex and Passenger Class
# ---------------------------------------------------------

print("\nSurvival Rate by Sex & Passenger Class")

for gender in df["sex"].unique():

    for pclass in sorted(df["pclass"].unique()):

        subset = df[
            (df["sex"] == gender) &
            (df["pclass"] == pclass)
        ]

        if len(subset) == 0:
            continue

        survived = len(
            subset[
                subset["survived"] == 1
            ]
        )

        rate = (survived / len(subset)) * 100

        print(
            f"{gender:<8} | Class {pclass} : {rate:.2f}%"
        )
        # ==========================================================
# CORRELATION MATRIX
# ==========================================================

print("\n" + "=" * 70)
print("CORRELATION MATRIX")
print("=" * 70)

corr_columns = [
    "survived",
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

corr_df = df[corr_columns]

corr_matrix = corr_df.corr()

print(corr_matrix)

# Save Correlation Matrix
corr_matrix.to_csv("output/correlation_matrix.csv")

# ==========================================================
# HEATMAP
# ==========================================================

plt.figure(figsize=(8,6))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("output/heatmap.png")

plt.close()

print("Heatmap Saved.")

# ==========================================================
# TOP 2 STRONGEST CORRELATIONS
# ==========================================================

print("\n" + "=" * 70)
print("TOP 2 STRONGEST CORRELATIONS")
print("=" * 70)

corr_pairs = []

for i in range(len(corr_columns)):
    for j in range(i + 1, len(corr_columns)):

        value = corr_matrix.iloc[i, j]

        corr_pairs.append(
            (
                corr_columns[i],
                corr_columns[j],
                abs(value),
                value
            )
        )

corr_pairs = sorted(
    corr_pairs,
    key=lambda x: x[2],
    reverse=True
)

print("1.")
print(
    corr_pairs[0][0],
    "<->",
    corr_pairs[0][1],
    "=",
    round(corr_pairs[0][3],3)
)

print()

print("2.")
print(
    corr_pairs[1][0],
    "<->",
    corr_pairs[1][1],
    "=",
    round(corr_pairs[1][3],3)
)

# ==========================================================
# MULTIVARIATE CHART 1
# Survival by Sex
# ==========================================================

plt.figure(figsize=(6,5))

sns.barplot(
    data=df,
    x="sex",
    y="survived"
)

plt.title("Survival Rate by Sex")

plt.tight_layout()

plt.savefig("output/chart1.png")

plt.close()

# ==========================================================
# MULTIVARIATE CHART 2
# Survival by Passenger Class
# ==========================================================

plt.figure(figsize=(6,5))

sns.barplot(
    data=df,
    x="pclass",
    y="survived"
)

plt.title("Survival Rate by Passenger Class")

plt.tight_layout()

plt.savefig("output/chart2.png")

plt.close()

# ==========================================================
# MULTIVARIATE CHART 3
# Age vs Survival
# ==========================================================

plt.figure(figsize=(7,5))

sns.boxplot(
    data=df,
    x="survived",
    y="age"
)

plt.title("Age vs Survival")

plt.tight_layout()

plt.savefig("output/chart3.png")

plt.close()

# ==========================================================
# MULTIVARIATE CHART 4
# Fare vs Passenger Class
# ==========================================================

plt.figure(figsize=(7,5))

sns.boxplot(
    data=df,
    x="pclass",
    y="fare"
)

plt.title("Fare by Passenger Class")

plt.tight_layout()

plt.savefig("output/chart4.png")

plt.close()

print("All Multivariate Charts Saved.")

# ==========================================================
# Z-SCORE STANDARDIZATION
# ==========================================================

print("\n" + "=" * 70)
print("STANDARDIZATION")
print("=" * 70)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

standardized = scaler.fit_transform(
    df[
        [
            "age",
            "fare"
        ]
    ]
)

standardized_df = pd.DataFrame(
    standardized,
    columns=[
        "age_zscore",
        "fare_zscore"
    ]
)

print("\nBefore Standardization")

print(
    df[
        [
            "age",
            "fare"
        ]
    ].agg(
        [
            "mean",
            "std"
        ]
    )
)

print("\nAfter Standardization")

print(
    standardized_df.agg(
        [
            "mean",
            "std"
        ]
    )
)

standardized_df.to_csv(
    "output/zscore_data.csv",
    index=False
)

print("\nStandardized Data Saved.")

print("\nEDA COMPLETED SUCCESSFULLY.")

