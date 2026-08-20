import pandas as pd
import os, re, numpy as np, json

DATA_DIR = "patient_data"
OUTPUT_FILE = "processed/patient_dataset.csv"

os.makedirs("processed", exist_ok=True)
all_data = []

def extract_glucose(value):
    """Extract numeric glucose from text like 'Glucose Levels: 118.00 mg/dL'"""
    match = re.search(r"(\d+\.?\d*)", str(value))
    return float(match.group(1)) if match else np.nan

def load_metadata_from_json(patient_id):
    """Optional: if you saved metadata.json, load it here.
    For now, we’ll skip and mark unknowns."""
    return {}

for file in os.listdir(DATA_DIR):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(DATA_DIR, file)
    df = pd.read_csv(path)

    # Extract numeric glucose values
    df["glucose"] = df["raw_reading"].apply(extract_glucose)
    df["valid"] = ~df["raw_reading"].str.contains("No finger", na=False)

    # Filter valid rows
    valid_df = df[df["valid"] & df["glucose"].notna()]

    # Aggregate features
    patient_id = df["patient_id"].iloc[0]
    avg_glucose = valid_df["glucose"].mean()
    min_glucose = valid_df["glucose"].min()
    max_glucose = valid_df["glucose"].max()
    count = len(valid_df)

    # Extract metadata from filename: "id_name.csv"
    name = file.split("_",1)[-1].replace(".csv","")

    record = {
        "patient_id": patient_id,
        "name": name,
        "avg_glucose": round(avg_glucose,2),
        "min_glucose": round(min_glucose,2),
        "max_glucose": round(max_glucose,2),
        "reading_count": count
    }
    all_data.append(record)

# Combine all patient summaries
final_df = pd.DataFrame(all_data)
final_df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Processed dataset saved to {OUTPUT_FILE}")
print(final_df.head())
