import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

st.title("📉 Customer Churn Predictor")
st.write("Predict whether a customer is likely to cancel their subscription based on usage and billing metrics.")

@st.cache_resource
def build_model():
    # Generate mock synthetic data for a telecom/SaaS company
    np.random.seed(42)
    n_samples = 1000
    
    # Features: Tenure (months), MonthlyCharge, TotalUsageGB, SupportCalls
    tenure = np.random.randint(1, 72, n_samples)
    monthly_charge = np.random.uniform(20.0, 150.0, n_samples)
    total_usage_gb = np.random.uniform(10.0, 500.0, n_samples)
    support_calls = np.random.randint(0, 10, n_samples)
    
    # Churn logic (heuristic for synthetic data)
    churn = np.where((support_calls > 4) | ((tenure < 6) & (monthly_charge > 100)), 1, 0)
    
    df = pd.DataFrame({
        'Tenure': tenure,
        'MonthlyCharge': monthly_charge,
        'TotalUsageGB': total_usage_gb,
        'SupportCalls': support_calls
    })
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_scaled, churn)
    
    return model, scaler

with st.spinner("Training predictive model..."):
    model, scaler = build_model()

st.sidebar.header("Customer Profile")
u_tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
u_monthly_charge = st.sidebar.number_input("Monthly Charge ($)", 20.0, 200.0, 65.0)
u_usage = st.sidebar.slider("Monthly Data Usage (GB)", 5.0, 1000.0, 150.0)
u_support_calls = st.sidebar.slider("Support Calls in Last 6 Months", 0, 15, 1)

if st.button("Predict Churn Risk"):
    with st.spinner("Analyzing profile..."):
        input_data = np.array([[u_tenure, u_monthly_charge, u_usage, u_support_calls]])
        input_scaled = scaler.transform(input_data)
        
        churn_prob = model.predict_proba(input_scaled)[0][1]
        
        st.markdown("---")
        if churn_prob > 0.5:
            st.error(f"⚠️ **High Churn Risk!** (Probability: {churn_prob:.1%})")
            st.write("This customer exhibits patterns strongly associated with cancellation.")
            
            st.subheader("Recommended Retention Actions:")
            if u_support_calls > 3:
                st.write("- **Proactive Support:** Reach out directly to resolve outstanding technical issues.")
            if u_monthly_charge > 80:
                st.write("- **Discount Offer:** Provide a temporary 15% discount on their monthly bill.")
        else:
            st.success(f"✅ **Low Churn Risk** (Probability: {churn_prob:.1%})")
            st.write("This customer is likely to remain subscribed.")
            
st.markdown("---")
st.markdown("*Built using Scikit-Learn RandomForest & Streamlit.*")
