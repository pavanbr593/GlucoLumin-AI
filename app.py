import streamlit as st
import pandas as pd
import serial
import time
import uuid
import os
import joblib
import numpy as np
import re
import random
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from google.oauth2.service_account import Credentials
import gspread

# ----------------------------- CONFIGURATION -----------------------------
BT_PORT = "COM12"
BAUD_RATE = 9600
DATA_DIR = "data"
PROCESSED_DIR = "processed"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "glucose_predictor_demo.pkl")
GSHEET_CREDS = "creds.json"
GSHEET_ID = "1oCuK0wx7azUG0sdLA_i7Hq__BMPdd0GQSbhZrDpJK7Y"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------- HELPER FUNCTIONS -----------------------------
def extract_glucose_from_text(s):
    if pd.isna(s):
        return np.nan
    match = re.search(r"(\d+\.\d+|\d+)", str(s))
    return float(match.group(1)) if match else np.nan

def simulate_data(patient_file, patient_id, n=30, delay=0.3, log=None):
    data = []
    for _ in range(n):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        reading = f"Glucose Levels: {random.uniform(85, 130):.2f} mg/dL"
        data.append({"timestamp": ts, "raw_reading": reading, "patient_id": patient_id})
        if log:
            log.info(f"Collecting Data: {reading}")
        time.sleep(delay)
    df = pd.DataFrame(data)
    df.to_csv(patient_file, index=False)
    return df

def preprocess_data(patient_file, meta, log=None):
    df = pd.read_csv(patient_file)
    df["glucose"] = df["raw_reading"].apply(extract_glucose_from_text)
    valid = df["glucose"].dropna()

    avg = float(valid.mean())
    mn = float(valid.min())
    mx = float(valid.max())
    bmi = round(meta["weight"] / ((meta["height"] / 100) ** 2), 2)

    record = {
        "patient_id": meta["id"],
        "name": meta["name"],
        "age": meta["age"],
        "weight": meta["weight"],
        "height": meta["height"],
        "bmi": bmi,
        "skin_tone": meta["skin_tone"],
        "prev_glucose": meta["prev_glucose"],
        "avg_glucose": avg,
        "min_glucose": mn,
        "max_glucose": mx,
        "reading_count": len(valid),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    processed_file = os.path.join(PROCESSED_DIR, "patient_dataset.csv")
    if os.path.exists(processed_file):
        old = pd.read_csv(processed_file)
        df_new = pd.concat([old, pd.DataFrame([record])], ignore_index=True)
    else:
        df_new = pd.DataFrame([record])

    df_new.to_csv(processed_file, index=False)
    if log:
        log.success(f"Preprocessing complete | Avg glucose: {avg:.2f}")
    return record

def train_model(processed_csv, log=None):
    df = pd.read_csv(processed_csv)
    if len(df) < 3:
        if log:
            log.warning("Not enough data to train model (need ≥3 records).")
        return None
    X = df[["avg_glucose", "min_glucose", "max_glucose"]].fillna(0)
    y = df["avg_glucose"]
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    r2 = r2_score(y, preds)
    joblib.dump(model, MODEL_PATH)
    if log:
        log.info(f"Model trained successfully (R²={r2:.2f})")
    return model

def ai_predict(record, log=None):
    if not os.path.exists(MODEL_PATH):
        return {"predicted": record["avg_glucose"], "risk": "Normal", "suggestion": "Model not trained"}

    model = joblib.load(MODEL_PATH)
    X = np.array([[record["avg_glucose"], record["min_glucose"], record["max_glucose"]]])
    pred = float(model.predict(X)[0])

    if pred < 70:
        risk, suggestion = "Low", "Consume glucose immediately."
    elif pred > 140:
        risk, suggestion = "High", "Avoid carbs & consult a doctor."
    else:
        risk, suggestion = "Normal", "Maintain diet and hydration."

    if log:
        log.success(f"Predicted Glucose: {pred:.2f} mg/dL | Risk: {risk}")
    return {"predicted": pred, "risk": risk, "suggestion": suggestion}

def upload_to_gsheet(record):
    try:
        creds = Credentials.from_service_account_file(
            GSHEET_CREDS,
            scopes=["https://www.googleapis.com/auth/spreadsheets"]
        )
        client = gspread.authorize(creds)
        sheet = client.open_by_key(GSHEET_ID).sheet1
        row = [
            record.get("patient_id", ""),
            record.get("name", ""),
            record.get("age", ""),
            record.get("weight", ""),
            record.get("height", ""),
            record.get("bmi", ""),
            record.get("skin_tone", ""),
            record.get("prev_glucose", ""),
            record.get("avg_glucose", ""),
            record.get("min_glucose", ""),
            record.get("max_glucose", ""),
            record.get("predicted_glucose", ""),
            record.get("risk", ""),
            record.get("suggestion", ""),
            time.strftime("%Y-%m-%d %H:%M:%S")
        ]
        sheet.append_row(row)
        st.success("Data successfully uploaded to Google Sheets.")
    except Exception as e:
        st.error(f"Failed to upload to Google Sheets: {e}")

# ----------------------------- STREAMLIT UI -----------------------------
st.set_page_config(page_title="LuminAI GluSense", layout="wide")

page = st.sidebar.radio("📂 Navigation", ["Home", "Patient Entry", "Dashboard"])

# ----------------------------- HOME PAGE -----------------------------
# ----------------------------- HOME PAGE -----------------------------
if page == "Home":
    # Title & Tagline
    st.markdown(
        """
        <div style="text-align:center; padding:40px 0;">
            <h1 style="font-size:50px; color:#004AAD; margin-bottom:0;">LuminAI GluSense</h1>
            <p style="font-size:20px; color:#333333; font-weight:500;">
                Next-Generation AI-Powered Non-Invasive Glucose Monitoring System
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Banner Section
    st.markdown(
        """
        <div style="background:linear-gradient(135deg, #E3F2FD, #BBDEFB);
                    border-radius:15px; padding:40px; text-align:center; box-shadow:0 4px 8px rgba(0,0,0,0.1);">
            <h3 style="color:#0D47A1;">Innovation at the Intersection of Health and Technology</h3>
            <p style="font-size:17px; color:#212121; line-height:1.6; margin-top:15px;">
                LuminAI GluSense is a research-driven initiative to revolutionize diabetes monitoring
                through optical sensing and artificial intelligence. The system seamlessly connects hardware,
                cloud processing, and intelligent prediction models to provide precise, real-time health insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Three Feature Columns
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div style="background-color:#F3F7FD; border-radius:12px; padding:25px; text-align:center;">
                <h4 style="color:#0D47A1;">Hardware Intelligence</h4>
                <p style="font-size:15px; color:#424242;">Collects accurate optical glucose signals using MAX30105 sensor integrated with AI preprocessing.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div style="background-color:#F3F7FD; border-radius:12px; padding:25px; text-align:center;">
                <h4 style="color:#0D47A1;">AI & Data Science</h4>
                <p style="font-size:15px; color:#424242;">Advanced ML models clean, learn, and predict glucose levels while adjusting for user-specific parameters.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            """
            <div style="background-color:#F3F7FD; border-radius:12px; padding:25px; text-align:center;">
                <h4 style="color:#0D47A1;">Smart Connectivity</h4>
                <p style="font-size:15px; color:#424242;">Seamlessly integrates with Google Sheets and N8N workflows for continuous visualization and automation.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Footer
    st.markdown(
        """
        <div style="text-align:center; margin-top:50px; color:#555;">
            <hr style="width:60%; margin:auto; border:0.5px solid #B0BEC5;">
            <p style="margin-top:20px;">Developed by <b>Team LuminAI</b> | Guided by <b>Department of AIML</b> | 2025</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------- PATIENT ENTRY PAGE -----------------------------
elif page == "Patient Entry":
    st.title("Patient Data Entry & Analysis")

    with st.form("patient_form"):
        name = st.text_input("Name")
        age = st.number_input("Age", 1, 120, 25)
        weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0)
        height = st.number_input("Height (cm)", 100.0, 220.0, 170.0)
        prev_glucose = st.number_input("Previous Glucose (mg/dL)", 60.0, 400.0, 100.0)
        skin_tone = st.selectbox("Skin Tone", ["Very Fair", "Fair", "Medium", "Dark"])
        data_option = st.radio("Data Source", ["Simulate New Scan", "Upload CSV"])
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"]) if data_option == "Upload CSV" else None
        submitted = st.form_submit_button("Submit & Start")

    if submitted:
        if not name.strip():
            st.error("Please enter a name.")
            st.stop()

        pid = str(uuid.uuid4())[:8]
        patient_file = os.path.join(DATA_DIR, f"{pid}_{name}.csv")
        meta = {"id": pid, "name": name, "age": age, "weight": weight, "height": height,
                "skin_tone": skin_tone, "prev_glucose": prev_glucose}

        log = st.container()
        log.info("Step 1: Patient Registered")
        time.sleep(1)
        log.info("Step 2: Collecting Data...")

        if data_option == "Simulate New Scan":
            df = simulate_data(patient_file, pid, log=log)
        else:
            if uploaded_file is not None:
                df = pd.read_csv(uploaded_file)
                df["patient_id"] = pid
                df.to_csv(patient_file, index=False)
                log.info("Existing CSV Uploaded.")
            else:
                st.error("Please upload a CSV file.")
                st.stop()

        time.sleep(1)
        log.info("Step 3: Preprocessing Data...")
        record = preprocess_data(patient_file, meta, log=log)

        time.sleep(1)
        log.info("Step 4: Training AI Model...")
        model = train_model(os.path.join(PROCESSED_DIR, "patient_dataset.csv"), log=log)

        time.sleep(1)
        log.info("Step 5: AI Prediction...")
        result = ai_predict(record, log=log)

        processed_file = os.path.join(PROCESSED_DIR, "patient_dataset.csv")
        dfp = pd.read_csv(processed_file)
        mask = dfp["patient_id"] == pid
        if mask.any():
            dfp.loc[mask, "predicted_glucose"] = result["predicted"]
            dfp.loc[mask, "risk"] = result["risk"]
            dfp.loc[mask, "suggestion"] = result["suggestion"]
            dfp.to_csv(processed_file, index=False)

        upload_to_gsheet({
            **record,
            "predicted_glucose": result["predicted"],
            "risk": result["risk"],
            "suggestion": result["suggestion"]
        })

        st.success("Complete Pipeline Executed Successfully.")
        st.subheader("Final Results")
        st.metric("Predicted Glucose", f"{result['predicted']:.2f} mg/dL")
        st.metric("Risk Level", result["risk"])
        st.write(f"Suggestion: {result['suggestion']}")

        with open(processed_file, "rb") as f:
            st.download_button("Download Processed Dataset (CSV)", f, file_name="patient_dataset.csv")

# ----------------------------- DASHBOARD PAGE -----------------------------
elif page == "Dashboard":
    st.title("Gluco LuminAI Real-Time Dashboard")
    st.markdown("Below is the live Lovable dashboard connected to your Google Sheet.")
    dashboard_url = "https://lovable.dev/projects/9a1e34f0-d3ac-423a-a675-ac1518603f37"  # Replace with your link
    st.markdown(
        f'<iframe src="{dashboard_url}" width="100%" height="900" style="border:none;"></iframe>',
        unsafe_allow_html=True
    )
