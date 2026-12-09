
import streamlit as st
import requests

# FastAPI backend URL
API_URL = "http://127.0.0.1:8000/predict"

# Page configuration
st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Header
st.title("📊 Telco Customer Churn Prediction")

st.write(
    "Predict customer churn using a Random Forest "
    "Machine Learning model."
)

st.divider()

# Input section
st.subheader("Customer Details")

tenure = st.number_input(
    "Customer Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12,
    step=1
)

# Prediction
if st.button("Predict Churn", type="primary"):

    payload = {
        "tenure": int(tenure)
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        prediction = result["prediction"]
        probability = result["churn_probability"]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Customer Tenure",
                f"{tenure} Months"
            )

        with col2:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.1f}%"
            )

        if prediction == "Yes":
            st.error("⚠️ Customer is likely to Churn")
        else:
            st.success("✅ Customer is likely to Stay")

        st.subheader("Churn Probability")
        st.progress(float(probability))

        with st.expander("View API Response"):
            st.json(result)

    except requests.exceptions.ConnectionError:
        st.error(
            "Backend is not running. "
            "Please start FastAPI first."
        )

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")

    except Exception as e:
        st.error(f"Error: {e}")

st.divider()

st.caption(
    "Machine Learning: Random Forest | "
    "Backend: FastAPI | Frontend: Streamlit"
)
