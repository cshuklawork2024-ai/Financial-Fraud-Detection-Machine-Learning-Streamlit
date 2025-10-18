# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("💳 Financial Fraud Detection — Demo")

# Load models & scaler
@st.cache_resource
def load_artifacts():
    rf = joblib.load("rf_model.pkl")
    xgb = joblib.load("xgb_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return rf, xgb, scaler

rf_model, xgb_model, scaler = load_artifacts()

model_choice = st.selectbox("Choose model for prediction:", ["RandomForest", "XGBoost"])

uploaded_file = st.file_uploader("Upload a CSV file with transaction rows (same columns as training data)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write(f"Uploaded {df.shape[0]} rows.")
    st.dataframe(df.head())

    # Preprocess Time & Amount
    df_proc = df.copy()
    if 'Time' in df_proc.columns and 'Amount' in df_proc.columns:
        df_proc[['Time','Amount']] = scaler.transform(df_proc[['Time','Amount']])
    else:
        st.error("CSV must contain 'Time' and 'Amount' columns.")
        st.stop()

    # Align columns with model
    feature_cols = rf_model.feature_names_in_ if model_choice=="RandomForest" else xgb_model.feature_names_in_
    df_proc_aligned = df_proc.reindex(columns=feature_cols, fill_value=0)

    # Predict
    model = rf_model if model_choice=="RandomForest" else xgb_model
    probs = model.predict_proba(df_proc_aligned)[:, 1]  # probability of class 1
    preds = (probs >= 0.5).astype(int)

    df['fraud_prob'] = probs
    df['predicted_fraud'] = preds

    # Show top suspicious transactions
    topn = st.number_input("How many top suspicious rows to show?", min_value=5, max_value=100, value=10)
    st.subheader(f"Top {topn} transactions by predicted fraud probability")
    st.dataframe(df.sort_values("fraud_prob", ascending=False).head(topn))

    # Summary stats
    st.markdown("### Predictions summary")
    st.write(df['predicted_fraud'].value_counts())

    # SHAP (on small subset) - optional
    if st.button("Show SHAP summary (sample)"):
        sample = df_proc_aligned.sample(n=min(200, len(df_proc_aligned)), random_state=42)
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(sample)

        # Handle binary vs multi-class shap_values
        if isinstance(shap_vals, list):  # multi-class classifier
            shap_to_plot = shap_vals[1]  # class 1
        else:  # binary classifier
            shap_to_plot = shap_vals

        st.subheader("SHAP summary (class 1)")
        fig = shap.summary_plot(shap_to_plot, sample, plot_type="bar", show=False)
        st.pyplot(bbox_inches='tight')

    st.success("Done!")
else:
    st.info("Upload a CSV to run predictions.")