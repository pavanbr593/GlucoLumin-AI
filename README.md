<div align="center">

# 🩸 GlucoLumin-AI

### Non-Invasive Blood Glucose Estimation using PPG Signals & Machine Learning

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32-000000?style=flat-square&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/status-research%20prototype-yellow?style=flat-square)]()

*An experimental AI system exploring non-invasive glucose estimation through optical PPG signals — combining embedded sensing, signal processing, and machine learning in one end-to-end pipeline.*

</div>

---

## 🌟 Overview

**GlucoLumin-AI** investigates whether **Photoplethysmography (PPG)** — the same optical technology behind smartwatch heart-rate sensors — can be used to estimate blood glucose levels without a single drop of blood. The project pairs a low-cost **ESP32** sensing rig with a Python-based ML pipeline and a live **Streamlit** dashboard, turning raw optical waveforms into real-time glucose predictions.

> ⚠️ **Disclaimer:** This is a research/educational prototype only. It is **not** a medical device and must not be used for diagnosis, monitoring, or treatment decisions.

---

## 🚀 Features

| | |
|---|---|
| 📡 | **PPG Signal Acquisition** — Optical waveform capture via ESP32 |
| 🤖 | **ML-Based Estimation** — Regression models trained on extracted signal features |
| 📊 | **Interactive Dashboard** — Live visualization and prediction via Streamlit |
| 🔬 | **Signal Processing** — Denoising, filtering, and feature extraction pipeline |
| 📈 | **Real-Time Workflow** — End-to-end path from sensor to prediction |
| 🧪 | **Experimental Approach** — Grounded in NIR spectroscopy + ML research |

---

## 🏗️ Architecture

```
   📟  PPG Sensor
        │
   🔧  ESP32
        │
   📡  Signal Acquisition
        │
   🧹  Preprocessing & Feature Extraction
        │
   🤖  Machine Learning Model
        │
   🩸  Glucose Estimation
        │
   📊  Streamlit Dashboard
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technologies |
|---|---|
| **Hardware** | ESP32, PPG / Optical Sensing |
| **Language** | Python |
| **ML & Data** | Scikit-learn, NumPy, Pandas |
| **Interface** | Streamlit |
| **Domain** | Signal Processing · Machine Learning |

</div>

---

## 📂 Project Structure

```
GlucoLumin-AI/
├── 1.Complete project guide what i have done so far/   # Documentation & project notes
├── src/                                                  # Core source code
├── models/                                               # Trained model artifacts
├── data/                                                 # Data handling scripts
├── app.py                                                # Streamlit dashboard entry point
├── requirements.txt                                      # Python dependencies
└── README.md
```

> 🔒 Dataset, trained model files, and credentials are intentionally excluded from the repository.

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/pavanbr593/GlucoLumin-AI.git
cd GlucoLumin-AI

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate     # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### ▶️ Run the App

```bash
streamlit run app.py
```

---

## 📊 Results

<div align="center">

### 🎯 ~82% Prediction Accuracy

*on the evaluated experimental dataset*

</div>

---

## 🔬 Research Foundation

This project builds on published research into estimating blood glucose using **Near-Infrared (NIR) spectroscopy** combined with machine learning techniques.

**📄 Reference Paper:**
> Non-Invasive Estimation of Blood Glucose by Near-Infrared Spectroscopy and Machine Learning

🔗 [Read on IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11450941)

---

<div align="center">

**⚠️ Research & Educational Prototype — Not for Medical Diagnosis or Treatment**

Made with 🩸 + 🤖 by [Pavan Bendre R](https://github.com/pavanbr593)

</div>
