import joblib
import pandas as pd

# ----------------------------
# Load Saved Pipeline
# ----------------------------

pipeline = joblib.load("best_pipeline.pkl")

print("Pipeline Loaded Successfully!")

# ----------------------------
# New Raw Passenger Data
# ----------------------------

new_passenger = pd.DataFrame({

    "pclass": [3],

    "sex": ["male"],

    "age": [28],

    "sibsp": [0],

    "parch": [0],

    "fare": [7.25],

    "embarked": ["S"]

})

# ----------------------------
# Prediction
# ----------------------------

prediction = pipeline.predict(new_passenger)

probability = pipeline.predict_proba(new_passenger)

print("\nPrediction")

if prediction[0] == 1:
    print("Passenger Survived")
else:
    print("Passenger Did Not Survive")

print("\nPrediction Probability")

print("Not Survived :", round(probability[0][0], 4))

print("Survived     :", round(probability[0][1], 4))