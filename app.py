"""
app.py
------
Streamlit dashboard for the Customer Churn Prediction mini-project.

Features (per SRS section 3.3):
- Upload/select a CSV of new customer records
- Display predictions (churn / no churn) in a table
- Show at least one chart
- Display the model's test-set accuracy
- Single-customer prediction via input fields (stretch goal)

Run:
    streamlit run app.py
"""

import os
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "model.pkl"
DEFAULT_DATA_PATH = "data/dataset.csv"

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def clean_input_df(df: pd.DataFrame, numeric_features, categorical_features) -> pd.DataFrame:
    df = df.copy()
    for col in numeric_features:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    for col in categorical_features:
        if col in df.columns:
            if df[col].isna().any():
                mode = df[col].mode()
                fill_val = mode.iloc[0] if not mode.empty else "Unknown"
                df[col] = df[col].fillna(fill_val)
    return df


def main():
    st.title("📊 Customer Churn Prediction Dashboard")
    st.caption("ML Mini Project — Logistic Regression trained on customer records")

    artifact = load_model()

    if artifact is None:
        st.error(
            "No trained model found. Run `python train_model.py` first to create model.pkl."
        )
        return

    pipeline = artifact["pipeline"]
    metrics = artifact["metrics"]
    numeric_features = artifact["numeric_features"]
    categorical_features = artifact["categorical_features"]
    all_features = numeric_features + categorical_features

    # --- Sidebar: model performance ---
    st.sidebar.header("Model Performance (test set)")
    st.sidebar.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    st.sidebar.metric("Precision", f"{metrics['precision']*100:.1f}%")
    st.sidebar.metric("Recall", f"{metrics['recall']*100:.1f}%")
    st.sidebar.caption(f"Evaluated on {metrics['test_size']} held-out customers")

    with st.sidebar.expander("Confusion matrix"):
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: No churn", "Actual: Churn"],
            columns=["Predicted: No churn", "Predicted: Churn"],
        )
        st.dataframe(cm_df)

    # --- File upload ---
    st.subheader("1. Upload customer data")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(input_df)} rows from uploaded file.")
    else:
        st.info("No file uploaded — using the sample dataset as a demo.")
        input_df = pd.read_csv(DEFAULT_DATA_PATH)

    missing_cols = [c for c in all_features if c not in input_df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        return

    cleaned_df = clean_input_df(input_df, numeric_features, categorical_features)

    # --- Predictions ---
    st.subheader("2. Predictions")
    X = cleaned_df[all_features]
    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)[:, 1]

    result_df = input_df.copy()
    result_df["predicted_churn"] = ["Yes" if p == 1 else "No" for p in preds]
    result_df["churn_probability"] = probs.round(3)

    st.dataframe(result_df, use_container_width=True)

    csv_out = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions as CSV",
        data=csv_out,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )

    # --- Charts ---
    st.subheader("3. Charts")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Predicted churn counts**")
        churn_counts = result_df["predicted_churn"].value_counts()
        st.bar_chart(churn_counts)

    with col2:
        st.markdown("**Churn rate by contract type**")
        if "contract_type" in result_df.columns:
            rate_by_contract = (
                result_df.assign(is_churn=(result_df["predicted_churn"] == "Yes").astype(int))
                .groupby("contract_type")["is_churn"]
                .mean()
            )
            st.bar_chart(rate_by_contract)
        else:
            st.write("No `contract_type` column available for this chart.")

    # --- Single customer prediction (stretch goal) ---
    st.subheader("4. Predict a single customer")
    with st.form("single_customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            tenure_months = st.number_input(
                "Tenure (months)", min_value=0, max_value=100, value=12
            )
        with c2:
            monthly_charges = st.number_input(
                "Monthly charges ($)", min_value=0.0, max_value=500.0, value=65.0
            )
            contract_type = st.selectbox(
                "Contract type", ["Month-to-month", "One year", "Two year"]
            )
        with c3:
            internet_service = st.selectbox(
                "Internet service", ["DSL", "Fiber optic", "No"]
            )
            tech_support = st.selectbox("Tech support", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
            )

        submitted = st.form_submit_button("Predict")

        if submitted:
            single_df = pd.DataFrame(
                [
                    {
                        "age": age,
                        "tenure_months": tenure_months,
                        "monthly_charges": monthly_charges,
                        "contract_type": contract_type,
                        "internet_service": internet_service,
                        "tech_support": tech_support,
                        "payment_method": payment_method,
                    }
                ]
            )
            pred = pipeline.predict(single_df[all_features])[0]
            prob = pipeline.predict_proba(single_df[all_features])[0, 1]

            if pred == 1:
                st.error(f"⚠️ Predicted: Likely to CHURN (probability: {prob:.1%})")
            else:
                st.success(f"✅ Predicted: Likely to STAY (churn probability: {prob:.1%})")


if __name__ == "__main__":
    main()
