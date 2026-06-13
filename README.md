# Customer Churn Predictor

A Machine Learning web application designed to help SaaS and telecom businesses identify customers who are at high risk of canceling their subscriptions (churning).

## Features
- **Predictive Analytics:** Uses a Scikit-Learn `RandomForestClassifier` to analyze user metrics like tenure, monthly charges, support history, and usage.
- **Interactive Dashboard:** Built with `Streamlit`, allowing support teams to input customer profiles and receive instant risk assessments.
- **Actionable Insights:** Automatically suggests targeted retention strategies (e.g., discounts, proactive support) based on the specific factors driving the churn risk.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mansib-0/Customer-Churn-Predictor.git
cd Customer-Churn-Predictor
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Start the web application:
```bash
streamlit run app.py
```
*(Note: This repository contains a baseline model trained on synthetic telecom data. For production use, replace the synthetic generation function in `app.py` with an actual customer dataset CSV.)*
