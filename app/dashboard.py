import streamlit as st
import requests
import pandas as pd
import os

# Page Configuration
st.set_page_config(page_title="JPMC Fraud Analytics Engine", layout="wide")

st.title("🛡️ Enterprise Fraud Analytics & Credit Risk Engine")
st.write("Real-time Transaction Risk Assessment powered by Graph ML & LightGBM")
st.markdown("---")

# Layout: 2 Columns (Input vs Results)
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Transaction Details Input")
    
    # Form fields matching our API schema
    step = st.number_input("Step (Hour of Simulation)", min_value=1, value=1)
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=5000.0)
    
    st.markdown("*Sender Account Balances*")
    oldbalanceOrg = st.number_input("Sender Old Balance", min_value=0.0, value=10000.0)
    newbalanceOrig = st.number_input("Sender New Balance", min_value=0.0, value=5000.0)
    
    st.markdown("*Receiver Account Balances*")
    oldbalanceDest = st.number_input("Receiver Old Balance", min_value=0.0, value=0.0)
    newbalanceDest = st.number_input("Receiver New Balance", min_value=0.0, value=5000.0)
    
    st.markdown("*Graph Network Features (Multi-hop Metrics)*")
    source_out_degree = st.slider("Source Out-Degree (Outbound Links)", 0, 100, 2)
    source_in_degree = st.slider("Source In-Degree", 0, 100, 1)
    dest_out_degree = st.slider("Destination Out-Degree", 0, 100, 1)
    dest_in_degree = st.slider("Destination In-Degree (Inbound Links)", 0, 100, 12)
    
    st.markdown("*Transaction Type*")
    tx_type = st.selectbox("Select Type", ["TRANSFER", "CASH_OUT", "DEBIT", "PAYMENT"])

    # Derived Features calculation
    errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg
    errorBalanceDest = oldbalanceDest + amount - newbalanceDest

    # Map transaction type to dummy columns
    type_CASH_OUT = 1 if tx_type == "CASH_OUT" else 0
    type_DEBIT = 1 if tx_type == "DEBIT" else 0
    type_PAYMENT = 1 if tx_type == "PAYMENT" else 0
    type_TRANSFER = 1 if tx_type == "TRANSFER" else 0

    submit_button = st.button("Analyze Risk Score", type="primary")

with col2:
    st.subheader("📊 Live Risk Assessment Report")
    
    if submit_button:
        # Create JSON payload for FastAPI
        payload = {
            "step": step, "amount": amount,
            "oldbalanceOrg": oldbalanceOrg, "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest, "newbalanceDest": newbalanceDest,
            "errorBalanceOrig": errorBalanceOrig, "errorBalanceDest": errorBalanceDest,
            "source_out_degree": source_out_degree, "source_in_degree": source_in_degree,
            "dest_out_degree": dest_out_degree, "dest_in_degree": dest_in_degree,
            "type_CASH_OUT": type_CASH_OUT, "type_DEBIT": type_DEBIT,
            "type_PAYMENT": type_PAYMENT, "type_TRANSFER": type_TRANSFER
        }
        
        try:
            # Hit FastAPI /predict endpoint
            with st.spinner("Analyzing transaction network patterns..."):
                response = requests.post("http://127.0.0.1:8000/predict", json=payload)
                res_data = response.json()
            
            # Display results based on risk level
            risk = res_data["risk_level"]
            prob = res_data["fraud_probability"]
            
            if risk == "HIGH":
                st.error(f"🚨 ALERT: HIGH RISK TRANSACTION (Probability: {prob*100:.2f}%)")
            elif risk == "MEDIUM":
                st.warning(f"⚠️ WARNING: MEDIUM RISK (Probability: {prob*100:.2f}%)")
            else:
                st.success(f"✅ CLEAN: LOW RISK (Probability: {prob*100:.2f}%)")
                
            # Show Metrics
            st.metric(label="Fraud Probability", value=f"{prob*100:.2f}%", delta=f"{risk} RISK")
            
            # Display saved SHAP chart for explainability edge
            if os.path.exists("shap_summary.png"):
                st.markdown("---")
                st.subheader("💡 Explainable AI (XAI) - Feature Contributions")
                st.image("shap_summary.png", caption="Global Model Feature Impact via SHAP Values")
                
        except Exception as e:
            st.error(f"Could not connect to FastAPI Backend. Make sure it's running! Error: {e}")
    else:
        st.info("Fill the transaction details on the left and click 'Analyze Risk Score' to run model inference.")