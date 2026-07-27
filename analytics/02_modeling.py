import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from imblearn.over_sampling import SMOTE

from sklearn.model_selection import GridSearchCV

# =====================================================
# CREATE OUTPUT FOLDER
# =====================================================

os.makedirs("output", exist_ok=True)

# =====================================================
# LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv("titanic.csv")

print("="*70)
print("DATA LOADED")
print("="*70)

print(df.head())

# =====================================================
# FEATURES & TARGET
# =====================================================

features = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]

target = "survived"

X = df[features]

y = df[target]

# =====================================================
# STRATIFIED TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTrain Size :", X_train.shape)

print("Test Size  :", X_test.shape)

print("\nTarget Distribution")

print(y.value_counts(normalize=True))

# =====================================================
# PREPROCESSING
# =====================================================

numeric_features = [

    "age",
    "fare",
    "sibsp",
    "parch",
    "pclass"

]

categorical_features = [

    "sex",
    "embarked"

]

numeric_transformer = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(strategy="median")

        ),

        (

            "scaler",

            StandardScaler()

        )

    ]

)

categorical_transformer = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(strategy="most_frequent")

        ),

        (

            "encoder",

            OneHotEncoder(handle_unknown="ignore")

        )

    ]

)

preprocessor = ColumnTransformer(

    transformers=[

        (

            "num",

            numeric_transformer,

            numeric_features

        ),

        (

            "cat",

            categorical_transformer,

            categorical_features

        )

    ]

)

# =====================================================
# LOGISTIC REGRESSION PIPELINE
# =====================================================

logistic_pipeline = Pipeline(

    steps=[

        (

            "preprocessor",

            preprocessor

        ),

        (

            "classifier",

            LogisticRegression(max_iter=1000)

        )

    ]

)

print("\nTraining Logistic Regression...")

logistic_pipeline.fit(

    X_train,

    y_train

)

print("Completed")

# =====================================================
# DECISION TREE PIPELINE
# =====================================================

tree_pipeline = Pipeline(

    steps=[

        (

            "preprocessor",

            preprocessor

        ),

        (

            "classifier",

            DecisionTreeClassifier(

                random_state=42

            )

        )

    ]

)

print("\nTraining Decision Tree...")

tree_pipeline.fit(

    X_train,

    y_train

)

print("Completed")

# =====================================================
# RANDOM FOREST PIPELINE
# =====================================================

rf_pipeline = Pipeline(

    steps=[

        (

            "preprocessor",

            preprocessor

        ),

        (

            "classifier",

            RandomForestClassifier(

                random_state=42

            )

        )

    ]

)

print("\nTraining Random Forest...")

rf_pipeline.fit(

    X_train,

    y_train

)

print("Completed")

# =====================================================
# DECISION TREE VISUALIZATION
# =====================================================

feature_names = preprocessor.fit(X_train).get_feature_names_out()

plt.figure(figsize=(20,10))

plot_tree(

    tree_pipeline.named_steps["classifier"],

    feature_names=feature_names,

    class_names=["Not Survived","Survived"],

    filled=True,

    fontsize=7

)

plt.savefig(

    "output/decision_tree.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()

print("\nDecision Tree Saved Successfully.")

# =====================================================
# MODEL EVALUATION
# =====================================================

print("\n" + "="*70)
print("MODEL EVALUATION")
print("="*70)

models = {

    "Logistic Regression": logistic_pipeline,

    "Decision Tree": tree_pipeline,

    "Random Forest": rf_pipeline

}

results = []

for name, model in models.items():

    print("\n" + "-"*60)
    print(name)
    print("-"*60)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:,1]

    cm = confusion_matrix(y_test, y_pred)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    auc = roc_auc_score(y_test, y_prob)

    print("\nConfusion Matrix")

    print(cm)

    print("\nAccuracy :", round(accuracy,4))

    print("Precision:", round(precision,4))

    print("Recall   :", round(recall,4))

    print("F1 Score :", round(f1,4))

    print("ROC AUC  :", round(auc,4))

    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "AUC": auc

    })

    # ==========================================
    # Confusion Matrix Plot
    # ==========================================

    plt.figure(figsize=(5,4))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    plt.title(name + " Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(

        f"output/{name.replace(' ','_')}_confusion_matrix.png"

    )

    plt.close()

    # ==========================================
    # ROC Curve
    # ==========================================

    fpr, tpr, threshold = roc_curve(

        y_test,

        y_prob

    )

    plt.figure(figsize=(6,5))

    plt.plot(

        fpr,

        tpr,

        label=f"AUC = {auc:.3f}"

    )

    plt.plot(

        [0,1],

        [0,1],

        linestyle="--"

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(name + " ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        f"output/{name.replace(' ','_')}_ROC.png"

    )

    plt.close()

# =====================================================
# MODEL COMPARISON TABLE
# =====================================================

print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.round(4)

print(comparison_df)

comparison_df.to_csv(

    "output/model_comparison.csv",

    index=False

)

print("\nComparison Table Saved.")

# =====================================================
# BEST CLASSIFIER
# =====================================================

best_model = comparison_df.sort_values(

    by="Accuracy",

    ascending=False

).iloc[0]

print("\nBest Model")

print(best_model)

# =====================================================
# IMBALANCE HANDLING
# =====================================================

print("\n" + "="*70)
print("IMBALANCE HANDLING")
print("="*70)

print("\nClass Distribution")

print(y.value_counts())

print("\nPercentage")

print((y.value_counts(normalize=True)*100).round(2))

imbalance_results = []

# =====================================================
# BASELINE RANDOM FOREST
# =====================================================

baseline_model = Pipeline(

    steps=[

        ("preprocessor", preprocessor),

        ("classifier",

         RandomForestClassifier(

             random_state=42

         ))

    ]

)

baseline_model.fit(X_train, y_train)

baseline_pred = baseline_model.predict(X_test)

baseline_precision = precision_score(y_test, baseline_pred)

baseline_recall = recall_score(y_test, baseline_pred)

baseline_f1 = f1_score(y_test, baseline_pred)

imbalance_results.append({

    "Method":"Baseline",

    "Precision":baseline_precision,

    "Recall":baseline_recall,

    "F1":baseline_f1

})

print("\nBaseline Completed")

# =====================================================
# CLASS WEIGHT = BALANCED
# =====================================================

balanced_model = Pipeline(

    steps=[

        ("preprocessor", preprocessor),

        (

            "classifier",

            RandomForestClassifier(

                random_state=42,

                class_weight="balanced"

            )

        )

    ]

)

balanced_model.fit(X_train,y_train)

balanced_pred = balanced_model.predict(X_test)

balanced_precision = precision_score(y_test, balanced_pred)

balanced_recall = recall_score(y_test, balanced_pred)

balanced_f1 = f1_score(y_test, balanced_pred)

imbalance_results.append({

    "Method":"Balanced",

    "Precision":balanced_precision,

    "Recall":balanced_recall,

    "F1":balanced_f1

})

print("Balanced Model Completed")

# =====================================================
# SMOTE
# =====================================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


smote = SMOTE(

    random_state=42

)


# Apply SMOTE on training data

X_smote, y_smote = smote.fit_resample(

    X_train_processed,

    y_train

)


print("\nBefore SMOTE")

print(y_train.value_counts())


print("\nAfter SMOTE")

print(y_smote.value_counts())


smote_model = RandomForestClassifier(

    random_state=42

)


smote_model.fit(

    X_smote,

    y_smote

)


smote_pred = smote_model.predict(

    X_test_processed

)


smote_precision = precision_score(

    y_test,

    smote_pred

)


smote_recall = recall_score(

    y_test,

    smote_pred

)


smote_f1 = f1_score(

    y_test,

    smote_pred

)


imbalance_results.append({

    "Method": "SMOTE",

    "Precision": smote_precision,

    "Recall": smote_recall,

    "F1": smote_f1

})


print("SMOTE Completed")

# =====================================================
# RESULT TABLE
# =====================================================

imbalance_df = pd.DataFrame(

    imbalance_results

)

print("\n")

print(imbalance_df)

imbalance_df.to_csv(

    "output/imbalance_comparison.csv",

    index=False

)

print("\nImbalance Comparison Saved")

# =====================================================
# GRID SEARCH + OOB SCORE
# =====================================================

print("\n" + "="*70)
print("GRID SEARCH CV")
print("="*70)

rf_pipeline_grid = Pipeline(

    steps=[

        ("preprocessor", preprocessor),

        ("classifier",

            RandomForestClassifier(

                random_state=42,

                oob_score=True,

                bootstrap=True

            )

        )

    ]

)

param_grid = {

    "classifier__n_estimators":[100,200],

    "classifier__max_depth":[5,10,None],

    "classifier__max_features":["sqrt","log2"]

}

grid = GridSearchCV(

    estimator=rf_pipeline_grid,

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

print("\nRunning GridSearchCV...")

grid.fit(

    X_train,

    y_train

)

print("\nGrid Search Completed")

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest Cross Validation Score")

print(round(grid.best_score_,4))

best_pipeline = grid.best_estimator_

best_rf = best_pipeline.named_steps["classifier"]

print("\nOut Of Bag Score")

print(round(best_rf.oob_score_,4))

# ==========================================
# Save Grid Search Result
# ==========================================

grid_result = pd.DataFrame({

    "Best Parameter":[str(grid.best_params_)],

    "CV Score":[grid.best_score_],

    "OOB Score":[best_rf.oob_score_]

})

grid_result.to_csv(

    "output/gridsearch_results.csv",

    index=False

)

print("\nGrid Search Results Saved")

# ==========================================
# Best Model Prediction
# ==========================================

best_prediction = best_pipeline.predict(

    X_test

)

best_accuracy = accuracy_score(

    y_test,

    best_prediction

)

print("\nBest Random Forest Accuracy")

print(round(best_accuracy,4))

# =====================================================
# REGRESSION TASK
# Predict Fare
# =====================================================

print("\n" + "="*70)
print("LINEAR REGRESSION")
print("="*70)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

# -----------------------------------------------------
# Regression Features
# -----------------------------------------------------

regression_features = [
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "embarked"
]

X_reg = df[regression_features]

y_reg = df["fare"]

# -----------------------------------------------------
# Train Test Split
# -----------------------------------------------------

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(

    X_reg,
    y_reg,

    test_size=0.20,

    random_state=42

)

# -----------------------------------------------------
# Numeric & Categorical Columns
# -----------------------------------------------------

numeric_cols = [

    "survived",
    "pclass",
    "age",
    "sibsp",
    "parch"

]

categorical_cols = [

    "sex",
    "embarked"

]

# -----------------------------------------------------
# Preprocessing
# -----------------------------------------------------

numeric_pipeline = Pipeline(

    steps=[

        ("imputer",
         SimpleImputer(strategy="median")),

        ("scaler",
         StandardScaler())

    ]

)

categorical_pipeline = Pipeline(

    steps=[

        ("imputer",
         SimpleImputer(strategy="most_frequent")),

        ("encoder",
         OneHotEncoder(handle_unknown="ignore"))

    ]

)

regression_preprocessor = ColumnTransformer(

    transformers=[

        ("num",
         numeric_pipeline,
         numeric_cols),

        ("cat",
         categorical_pipeline,
         categorical_cols)

    ]

)

# -----------------------------------------------------
# Linear Regression Pipeline
# -----------------------------------------------------

regression_pipeline = Pipeline(

    steps=[

        ("preprocessor",
         regression_preprocessor),

        ("model",
         LinearRegression())

    ]

)

print("\nTraining Linear Regression...")

regression_pipeline.fit(

    X_train_reg,

    y_train_reg

)

print("Completed")

# -----------------------------------------------------
# Prediction
# -----------------------------------------------------

prediction = regression_pipeline.predict(

    X_test_reg

)

# -----------------------------------------------------
# Metrics
# -----------------------------------------------------

mae = mean_absolute_error(

    y_test_reg,

    prediction

)

rmse = np.sqrt(

    mean_squared_error(

        y_test_reg,

        prediction

    )

)

r2 = r2_score(

    y_test_reg,

    prediction

)

n = len(y_test_reg)

p = X_train_reg.shape[1]

adjusted_r2 = 1 - (

    (1-r2) *

    (n-1) /

    (n-p-1)

)

print("\nMAE          :", round(mae,4))

print("RMSE         :", round(rmse,4))

print("R2 Score     :", round(r2,4))

print("Adjusted R2  :", round(adjusted_r2,4))

# -----------------------------------------------------
# Residual Plot
# -----------------------------------------------------

residuals = y_test_reg - prediction

plt.figure(figsize=(7,5))

plt.scatter(

    prediction,

    residuals

)

plt.axhline(

    y=0,

    color="red",

    linestyle="--"

)

plt.xlabel("Predicted Fare")

plt.ylabel("Residual")

plt.title("Residual Plot")

plt.tight_layout()

plt.savefig(

    "output/residual_plot.png"

)

plt.close()

print("\nResidual Plot Saved")

# -----------------------------------------------------
# Save Regression Metrics
# -----------------------------------------------------

regression_result = pd.DataFrame({

    "MAE":[mae],

    "RMSE":[rmse],

    "R2":[r2],

    "Adjusted_R2":[adjusted_r2]

})

regression_result.to_csv(

    "output/regression_metrics.csv",

    index=False

)

print("\nRegression Metrics Saved")

# =====================================================
# FINAL MODEL COMPARISON
# =====================================================

print("\n" + "="*70)
print("FINAL MODEL COMPARISON")
print("="*70)

classification_table = comparison_df.copy()

classification_table = classification_table.round(4)

print("\nClassification Models")

print(classification_table)

print("\nRegression Metrics")

print(regression_result)

classification_table.to_csv(
    "output/classification_models.csv",
    index=False
)

regression_result.to_csv(
    "output/regression_models.csv",
    index=False
)

# =====================================================
# SAVE COMPLETE PIPELINE
# =====================================================

print("\n" + "="*70)
print("SAVING PIPELINE")
print("="*70)

joblib.dump(
    best_pipeline,
    "best_pipeline.pkl"
)

print("Pipeline Saved Successfully.")

# =====================================================
# LOAD PIPELINE
# =====================================================

loaded_pipeline = joblib.load(
    "best_pipeline.pkl"
)

print("Pipeline Loaded Successfully.")

# =====================================================
# RAW INPUT PREDICTION
# =====================================================

sample = pd.DataFrame({

    "pclass":[3],

    "sex":["male"],

    "age":[28],

    "sibsp":[0],

    "parch":[0],

    "fare":[7.25],

    "embarked":["S"]

})

prediction = loaded_pipeline.predict(sample)

probability = loaded_pipeline.predict_proba(sample)

print("\nPrediction on Raw Data")

print("Predicted Class :", prediction[0])

print("Probability :", probability)

# =====================================================
# SAVE SAMPLE PREDICTION
# =====================================================

prediction_df = pd.DataFrame({

    "Prediction":[prediction[0]],

    "Probability_Not_Survived":[probability[0][0]],

    "Probability_Survived":[probability[0][1]]

})

prediction_df.to_csv(

    "output/sample_prediction.csv",

    index=False

)

print("\nSample Prediction Saved.")

# =====================================================
# FINISHED
# =====================================================

print("\n" + "="*70)
print("MODULE 2 COMPLETED SUCCESSFULLY")
print("="*70)
