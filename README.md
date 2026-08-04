# 🏥 Predicting Healthcare Appointment No-Shows using Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vXbt2RS8ZK4r1d_OTf5iXDNvQjjspOcg#scrollTo=IEUdM_4e9w7I)
![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Integrated-green.svg)

Predicting medical appointment no-shows using XGBoost to optimize healthcare dynamic scheduling and maximize Recall (~68%). An end-to-end Machine Learning pipeline designed to minimize empty clinic slots and reduce financial & operational waste.

---

## 📌 Executive Summary
Medical appointment no-shows are a critical driver of inefficiency and lost revenue in healthcare systems. This project formulates a predictive system focusing on **maximizing Recall (Sensitivity)** to identify high-risk no-show patients before the appointment date, enabling proactive interventions (e.g., targeted SMS reminders, dynamic scheduling).

## 📊 Dataset & Challenge
* **Class Imbalance:** ~20% No-Show rate vs. 80% Attendance.
* **Primary Objective:** Maximize detection of True Positives (caught No-Shows) while reducing False Negatives (Type II Errors).
* **Core Evaluation Metric:** **ROC-AUC** and **Recall (Class 1)**.

---

## 🛠️ Machine Learning Workflow

`[Raw Data]` ➔ `[EDA & Cleaning]` ➔ `[Pre-Processing Pipeline]` ➔ `[Model Comparison]` ➔ `[Feature Importance]`

1. **Exploratory Data Analysis (EDA):** Uncovered strong non-linear relationships between appointment lead times (`waiting_time`), patient age, and attendance.
2. **Preprocessing & Leakage Prevention:** Applied stratified train-test splitting before fitting transformations (Scaling for numericals, One-Hot Encoding for categoricals).
3. **Imbalance Handling:** Utilized `class_weight='balanced'` in Logistic Regression/Random Forest and `scale_pos_weight` in XGBoost to penalize False Negatives.

---

## 📈 Model Performance & Results

We evaluated three candidate algorithms on the same test set:

| Model | ROC-AUC | Recall (No-Show) | Precision (No-Show) | Key Advantage |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression (Baseline)** | ~0.67 | High | Low | Interpretable baseline |
| **Random Forest** | ~0.72 | ~65.0% | ~34.0% | Captures feature interactions |
| **XGBoost (Winner)** | **~0.74** | **~68.5%** | **~35.2%** | **Best overall discrimination & balance** |

> **Key Takeaway:** Moving from a linear baseline to ensemble tree-based models boosted the ROC-AUC score from **0.67 to ~0.74**, proving that non-linear interaction terms (e.g., Lead Time × Age × SMS) are critical in predicting patient behavior.

---

## 🔑 Key Business Drivers & Recommendations

* **Lead Time (`waiting_time`):** The single strongest predictor. Probability of no-show rises exponentially after 14 days of waiting.
* **SMS Confirmation:** Patients receiving confirmation reminders showed significantly lower no-show rates.

### Operational Recommendations for Clinic Management:
1. **Dynamic Overbooking:** Implement targeted double-booking *only* for appointment slots flagged as high-risk by the XGBoost probability score.
2. **Two-Tier Reminders:** Schedule automated SMS confirmations at 7 days out, followed by a 24-hour quick-cancellation link to release slots back to the pool.

---

## 🚀 How to Run

### Option 1: Run directly in Google Colab (Recommended)
Click the **Open in Colab** badge at the top of this README to execute the notebook directly in your browser.

### Option 2: Run locally
```bash
# 1. Clone the repository 
git clone [https://github.com/EliasManca/Predicting-Healthcare-Appointment-No-Shows-using-Machine-Learning.git](https://github.com/EliasManca/Predicting-Healthcare-Appointment-No-Shows-using-Machine-Learning.git)

# 2. Navigate into the folder
cd healthcare-noshow-prediction

# 3. Install required libraries
pip install -r requirements.txt

# 4. Run the script / notebook
python main.py
