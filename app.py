import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ─── Page config ───────────────────────────────────
st.set_page_config(
    page_title="MOTOFIX — Smart Mechanic Matching",
    page_icon="🔧",
    layout="centered"
)

# ─── Load model and assets ─────────────────────────
@st.cache_resource
def load_assets():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, scaler, features

model, scaler, feature_names = load_assets()

# ─── Header ────────────────────────────────────────
st.title("🔧 MOTOFIX")
st.subheader("Smart Mechanic Matching System")
st.markdown(
    "**SW-ML-34** | Binary Classification "
    "using Logistic Regression | "
    "Makerere University FYP 2026"
)
st.divider()

st.markdown(
    "### Enter Service Request Details"
)
st.markdown(
    "Fill in the job details below to predict "
    "whether this mechanic is a **good match** "
    "for this service request."
)

# ─── Input form ────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    vehicle_type = st.selectbox(
        "Vehicle Type",
        ["Car", "Truck", "Van", 
         "Bus", "Motorcycle", "SUV"]
    )
    
    service_type = st.selectbox(
        "Service Type",
        ["Oil Change", "Tire Replacement",
         "Battery Replacement", "Engine Repair",
         "Brake Service", "Transmission Repair",
         "Towing"]
    )
    
    urgency_level = st.selectbox(
        "Urgency Level",
        ["Emergency", "Standard", "Scheduled"]
    )
    
    customer_type = st.selectbox(
        "Customer Type",
        ["Individual", "Business", "Fleet"]
    )
    
    payment_method = st.selectbox(
        "Payment Method",
        ["Cash", "Credit Card", "Insurance",
         "Mobile Money", "Company Invoice"]
    )
    
    follow_up = st.selectbox(
        "Follow-up Needed",
        ["Yes", "No"]
    )

with col2:
    total_cost = st.number_input(
        "Total Cost (USD)",
        min_value=0.0,
        max_value=5000.0,
        value=150.0,
        step=10.0
    )
    
    estimated_cost = st.number_input(
        "Estimated Cost (USD)",
        min_value=0.0,
        max_value=5000.0,
        value=140.0,
        step=10.0
    )
    
    service_duration = st.number_input(
        "Service Duration (Hours)",
        min_value=0.1,
        max_value=24.0,
        value=2.0,
        step=0.5
    )
    
    mileage = st.number_input(
        "Mileage at Service (km)",
        min_value=0,
        max_value=500000,
        value=50000,
        step=1000
    )
    
    tow_distance = st.number_input(
        "Tow Distance (Miles)",
        min_value=0.0,
        max_value=500.0,
        value=0.0,
        step=1.0
    )
    
    insurance_used = st.selectbox(
        "Insurance Claim Used",
        ["No", "Yes"]
    )
    
    warranty_valid = st.selectbox(
        "Is Warranty Valid",
        ["Yes", "No"]
    )

st.divider()

# ─── Encode inputs ─────────────────────────────────
def encode_inputs():
    vehicle_map = {
        "Car": 0, "Bus": 1, "Motorcycle": 2,
        "SUV": 3, "Truck": 4, "Van": 5
    }
    service_map = {
        "Battery Replacement": 0,
        "Brake Service": 1,
        "Engine Repair": 2,
        "Oil Change": 3,
        "Tire Replacement": 4,
        "Towing": 5,
        "Transmission Repair": 6
    }
    payment_map = {
        "Cash": 0, "Company Invoice": 1,
        "Credit Card": 2, "Insurance": 3,
        "Mobile Money": 4
    }
    urgency_map = {
        "Emergency": 0,
        "Scheduled": 1,
        "Standard": 2
    }
    customer_map = {
        "Business": 0,
        "Fleet": 1,
        "Individual": 2
    }

    input_data = {
        "Vehicle Type": vehicle_map[vehicle_type],
        "Service Type": service_map[service_type],
        "Total Cost": total_cost,
        "Payment Method": payment_map[payment_method],
        "Follow-up Needed": 1 if follow_up == "Yes" else 0,
        "Urgency Level": urgency_map[urgency_level],
        "Customer Type": customer_map[customer_type],
        "Service Duration Hours": service_duration,
        "Estimated Cost": estimated_cost,
        "Mileage at Service": mileage,
        "Insurance Claim Used": 1 if insurance_used == "Yes" else 0,
        "Tow Distance Miles": tow_distance,
        "Is Warranty Valid": 1 if warranty_valid == "Yes" else 0,
    }

    df = pd.DataFrame([input_data])
    df = df[feature_names]
    return df
# ─── Predict button ────────────────────────────────
if st.button(
    "🔍 Predict Mechanic Match",
    type="primary",
    use_container_width=True
):
    input_df = encode_inputs()
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.divider()
    st.markdown("### Prediction Result")

    if prediction == 1:
        st.success(
            "✅ GOOD MATCH — This mechanic is "
            "recommended for this service request."
        )
    else:
        st.error(
            "❌ NOT A GOOD MATCH — Consider "
            "assigning a different mechanic "
            "for this request."
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric(

            "Probability — Good Match",
            f"{probability[1]*100:.1f}%"
        )


    with col4:
        st.metric(
            "Probability — Not Good Match",
            f"{probability[0]*100:.1f}%"

        )


    st.divider()

    st.markdown("### Input Summary")
    st.dataframe(

        input_df,

        use_container_width=True
    )

    st.markdown(

        "**Model:** Logistic Regression | "

        "**Best F1 Score:** 0.4256 | "
        "**Dataset:** 50,000 automotive "

        "service records"

    )

# ─── Footer ────────────────────────────────────────
st.divider()

st.markdown(
    "**SW-ML-34** | Asiimire Patricia | "
    "Makerere University | "
    "Software Engineering FYP 2026 | "
    "MOTOFIX — Smart Vehicle Breakdown "
    "Response System"
)