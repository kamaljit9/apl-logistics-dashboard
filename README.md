# 🚚 APL Logistics — Late Delivery Risk Intelligence Dashboard

> **Machine Learning–Based Late Delivery Risk Prediction in Global Supply Chain Operations**  
> Unified Mentor | APL Logistics (KWE Group)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

---

## 📌 Project Overview

This project transforms APL Logistics' supply chain from **reactive delay management** to **predictive risk intelligence**. Using machine learning on 180,519 global shipment records, the system predicts late delivery risk **before** an order ships — enabling proactive intervention.

---

## 🎯 Problem Statement

APL Logistics faced:
- Unpredictable shipment delays causing SLA breaches
- High cost of last-minute fixes
- No system to prioritize high-risk orders early

---

## 📊 Dashboard Features

| Tab | Contents |
|-----|----------|
| 📊 Risk Overview | KPI cards, risk distribution, feature importance |
| 🔍 Order Prediction | Real-time risk scoring with explainability |
| 🗺️ Region & Mode Analysis | Heatmaps, market risk, category risk |
| ⚠️ Operations Panel | Action queue, stacked charts, recommended actions |
| 🤖 Model Performance | Metrics, confusion matrix, feature importance |

---

## 🤖 Models & Performance

| Model | ROC-AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| Logistic Regression | 0.9838 | 0.9697 | 0.9833 | 0.9764 |
| Random Forest | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| XGBoost | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

---

## 🛠️ Tech Stack

- **Python** — Core language
- **Scikit-learn** — Logistic Regression, Random Forest
- **XGBoost** — Gradient boosting model
- **Streamlit** — Interactive dashboard
- **Plotly** — Visualizations
- **Pandas / NumPy** — Data processing

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/apl-logistics-risk.git
cd apl-logistics-risk

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the dashboard
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repo → `main` branch → `app.py`
5. Click **Deploy!**

---

## 📁 Project Structure

```
apl-logistics-risk/
│
├── app.py                  # Main Streamlit dashboard
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .gitignore              # Git ignore rules
│
├── xgb_model.pkl           # Trained XGBoost model
├── rf_model.pkl            # Trained Random Forest model
├── lr_model.pkl            # Trained Logistic Regression model
├── scaler.pkl              # Feature scaler
├── meta.json               # EDA insights & risk metadata
└── test_predictions.csv    # Scored test orders
```

---

## 🔑 Key Findings

1. **Shipping Delay Gap** (actual − scheduled days) is the #1 predictor of late delivery risk
2. **First Class** shipping has a 95.3% late delivery rate — the highest of any mode
3. **Central Africa**, **Central America**, and **East Africa** are the highest-risk delivery regions

---

## 👨‍💻 Author

Built as part of the **Unified Mentor Data Science Internship Program**  
Client: APL Logistics (KWE Group)
