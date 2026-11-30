import streamlit as st
import pandas as pd
import numpy as np

from Inference.freight_cost_prediction import predict_freight_cost
from Inference.Flag_prediction import predicting_flag

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# Header Section
# --------------------------------------------------
st.markdown("""
# 📦 Vendor Invoice Intelligence Portal
### AI-Driven Freight Cost Prediction & Invoice Risk Flagging

This internal analytics portal leverages machine learning to:
- **Forecast freight costs accurately**
- **Detect risky or abnormal vendor invoices**
- **Reduce financial leakage and manual workload**
""")

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.title("🔍 Model Selection")
selected_model = st.sidebar.radio(
    "Choose Prediction Module",
    [
        "Freight Cost Prediction",
        "Invoice Manual Approval Flag"
    ]
)

# --------------------------------------------------
# Freight Cost Prediction
# --------------------------------------------------
if selected_model == "Freight Cost Prediction":

    with st.form("freight_form"):
        col1, col2 = st.columns(2)

        with col1:
            quantity = st.number_input(
                "📦 Quantity",
                min_value=1,
                value=1200
            )

        with col2:
            dollars = st.number_input(
                "💲 Invoice Dollars",
                min_value=1.0,
                value=18500.0
            )

        submit_freight = st.form_submit_button("🚀 Predict Freight Cost")

    if submit_freight:
        input_data = {
            "dollars": [dollars],
            "quantity": [quantity]
            
        }

        prediction = predict_freight_cost(input_data)['Predicted_Freight']

        st.success("Prediction completed successfully.")

        st.metric(
            label="📊 Estimated Freight Cost",
            value=f"${prediction[0]:,.2f}"
        )

# --------------------------------------------------
# Invoice Flag Prediction
# --------------------------------------------------

else:
    st.subheader("🧾 Invoice Manual Approval Prediction")

    st.markdown("""
**Objective:**
Predict whether a vendor invoice should be **flagged for manual approval**
based on abnormal cost, freight, or delivery patterns.
""")

    with st.form("invoice_flag_form"):
        col1, col2, col3,col4 = st.columns(4)

        # Column 1
        with col1:
            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=1,
                value=50
            )
            invoice_dollars = st.number_input(
                "Invoice Dollars",
                min_value=1.0,
                value=352.95
            )

            

        # Column 2
        with col2:
            freight = st.number_input(
                "Freight Cost",
                min_value=0.0,
                value=1.73
            )
            days_po_to_invoice = st.number_input(
                "Days to purcahse Order",
                min_value=1.0,
                value=50.0
            )
            

        # Column 3
        with col3:
            total_brands = st.number_input(
                "Total Brands",
                min_value=1.0,
                value=100.0
            )
            total_item_quantity = st.number_input(
                "Total Item Quantity",
                min_value=1,
                value=162
            )
            
            
        with col4:
            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=1.0,
                value=2476.0
            )
            avg_receiving_delay = st.number_input(
                "Recieving Delay",
                min_value=1.0,
                value=100.0
            )


        submit_flag = st.form_submit_button("🚨 Evaluate Invoice Risk")

    if submit_flag:
        input_data = {
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "freight": [freight],
            "days_po_to_invoice":[days_po_to_invoice],
            "total_barand":[total_brands],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars],
            "avg_receiving_delay":[avg_receiving_delay]
            
        }

        flag_prediction = predicting_flag(input_data)['Predicted_Flag']
        is_flagged = bool(flag_prediction[0])

        if is_flagged:
            st.error("🚨 Invoice requires **MANUAL APPROVAL**")
        else:
            st.success("✅ Invoice is **SAFE for Auto-Approval**")