import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/shipment_delay_model.joblib")
CONFIG_PATH = Path("models/form_config.json")

st.set_page_config(page_title="Supply Chain Risk Predictor", page_icon="🚚", layout="wide")

st.title("🚚 Supply Chain Risk & Shipment Delay Prediction")
st.caption("Predict whether a shipment may be delayed and estimate its delay-risk category.")

if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
    st.error("Trained model files are missing. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)

st.subheader("Enter shipment details")
st.info("Enter information expected to be known when the shipment is planned. Do not enter actual delivery outcomes.")

values = {}
with st.form("shipment_form"):
    left, right = st.columns(2)
    for i, col in enumerate(config["features"]):
        target_col = left if i % 2 == 0 else right
        with target_col:
            if col in config["categorical"]:
                options = config["categorical"][col]
                if not options:
                    values[col] = st.text_input(col)
                else:
                    values[col] = st.selectbox(col, options)
            else:
                default = config["numeric_defaults"].get(col, 0.0)
                values[col] = st.number_input(col, value=float(default))
    submitted = st.form_submit_button("Predict shipment risk", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=config["features"])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    delayed_probability = float(probabilities[classes.index(1)]) if 1 in classes else 0.0

    if delayed_probability < 0.30:
        risk = "Low Risk"
        color = "success"
    elif delayed_probability < 0.70:
        risk = "Medium Risk"
        color = "warning"
    else:
        risk = "High Risk"
        color = "error"

    st.divider()
    a, b, c = st.columns(3)
    a.metric("Prediction", "Delayed" if prediction == 1 else "On Time")
    b.metric("Delay probability", f"{delayed_probability:.1%}")
    c.metric("Risk category", risk)

    if prediction == 1:
        st.warning("The model predicts that this shipment may be delayed.")
    else:
        st.success("The model predicts that this shipment is likely to arrive on time.")

    st.caption("Risk bands (30% and 70%) are illustrative project thresholds, not industry standards. Validate and tune them using business requirements.")

st.divider()
st.subheader("Project information")
st.write(
    "This academic prototype uses historical DataCo supply-chain records. "
    "Predictions are estimates based on patterns in the training data and should not be treated as guaranteed delivery outcomes."
)
