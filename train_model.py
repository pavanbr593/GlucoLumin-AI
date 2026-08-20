import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib, os

os.makedirs("model", exist_ok=True)

# Load prepared dataset
df = pd.read_csv("processed/ml_ready.csv")

# Feature selection
X = df[["age","weight","height","bmi","previous_glucose","avg_glucose","min_glucose","max_glucose","glucose_diff"] +
       [c for c in df.columns if "skin_tone_" in c]]
y = df["avg_glucose"]   # can be changed to lab glucose target later

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model training
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluation
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print(f"✅ Model trained. MAE: {mae:.2f}, R²: {r2:.3f}")

# Save model
joblib.dump(model, "model/glucose_predictor.pkl")
print("💾 Model saved at model/glucose_predictor.pkl")
