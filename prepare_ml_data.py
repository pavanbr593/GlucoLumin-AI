import pandas as pd, numpy as np

df = pd.read_csv("processed/patient_dataset.csv")

# Mock patient metadata for demo (later merge from your Streamlit form)
meta = pd.DataFrame({
    "patient_id": df["patient_id"],
    "age": [25, 30],
    "weight": [70, 82],
    "height": [175, 172],
    "skin_tone": ["Medium", "Dark"],
    "previous_glucose": [110, 130]
})

data = pd.merge(df, meta, on="patient_id", how="left")

# Derived features
data["bmi"] = data["weight"] / ((data["height"]/100)**2)
data["glucose_diff"] = data["avg_glucose"] - data["previous_glucose"]

# Convert categorical features
data = pd.get_dummies(data, columns=["skin_tone"], drop_first=True)

data.to_csv("processed/ml_ready.csv", index=False)
print("✅ ML dataset ready:", data.shape)
print(data.head())
