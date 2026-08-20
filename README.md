 GlucoLumin-AI

Non-Invasive Blood Glucose Estimation using PPG Signals & Machine Learning

GlucoLumin-AI is an AI-powered system that explores non-invasive blood glucose estimation using optical PPG (Photoplethysmography) signals and machine learning. The project combines an ESP32-based sensing setup with a Python ML backend and an interactive dashboard.

🚀 Features

* 📡 PPG signal acquisition using ESP32
* 🤖 Machine learning-based glucose estimation
* 📊 Interactive Streamlit dashboard
* 🔬 Signal processing and feature extraction
* 📈 Real-time prediction workflow
* 🧪 Experimental non-invasive glucose estimation approach

🏗️ Architecture

PPG Sensor
    ↓
ESP32
    ↓
Signal Acquisition
    ↓
Preprocessing & Feature Extraction
    ↓
Machine Learning Model
    ↓
Glucose Estimation
    ↓
Streamlit Dashboard

🛠️ Tech Stack

* Python
* Scikit-learn
* NumPy / Pandas
* Streamlit
* ESP32
* PPG / Optical Sensing
* Machine Learning

📂 Project Structure

GlucoLumin-AI/
├── 1.Complete project guide what i have done so far/
├── src/
├── models/
├── data/
├── app.py
├── requirements.txt
└── README.md

Dataset/model files and credentials are intentionally excluded from the repository.

⚙️ Installation

git clone https://github.com/pavanbr593/GlucoLumin-AI.git
cd GlucoLumin-AI
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

📊 Results

The current experimental system achieved approximately 82% prediction accuracy on the evaluated dataset.

⚠️ This project is a research/educational prototype and is not intended for medical diagnosis or treatment.

🔬 Research

The project is based on research into estimating blood glucose using Near-Infrared/optical signals and machine learning.

Research Paper:
Non-Invasive Estimation of Blood Glucose by Near-Infrared Spectroscopy and Machine Learning
https://ieeexplore.ieee.org/abstract/document/11450941 