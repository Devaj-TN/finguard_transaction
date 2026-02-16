import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, roc_auc_score

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="FinGuard AI", layout="wide")

st.title("💳 FinGuard AI")
st.subheader("Fraudulent Transaction Detection & Risk Profiling")

# ==============================
# LOAD DATA
# ==============================
@st.cache_data
def load_data():
    return pd.read_csv("finguard_transaction_data_realistic.csv")

df = load_data()

# ==============================
# TRAIN MODEL
# ==============================
@st.cache_resource
def train_model(df):

    df_model = df.copy()

    # 🔥 SAFE BALANCE DIFFERENCE CREATION
    balance_cols = [col for col in df_model.columns if "Balance" in col]

    if len(balance_cols) >= 2:
        df_model["Balance_Difference"] = (
            df_model[balance_cols[0]] -
            df_model[balance_cols[1]]
        )

    X = df_model.drop("Is_Fraud", axis=1)
    y = df_model["Is_Fraud"]

    numeric_features = X.select_dtypes(include=['int64','float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    return pipeline, accuracy, recall, precision, auc

model, accuracy, recall, precision, auc = train_model(df)

# ==============================
# SIDEBAR METRICS
# ==============================
st.sidebar.header("📊 Model Performance")

st.sidebar.metric("Accuracy", f"{accuracy:.3f}")
st.sidebar.metric("Recall", f"{recall:.3f}")
st.sidebar.metric("Precision", f"{precision:.3f}")
st.sidebar.metric("ROC-AUC", f"{auc:.3f}")

# ==============================
# USER INPUT
# ==============================
st.markdown("### Enter Transaction Details")

# Use first row template to keep full structure
template_row = df.drop("Is_Fraud", axis=1).iloc[0]

input_data = {}

for col in template_row.index:
    if df[col].dtype == "object":
        input_data[col] = st.selectbox(col, df[col].unique())
    elif "Timestamp" in col:
        input_data[col] = st.text_input(col, str(template_row[col]))
    else:
        input_data[col] = st.number_input(col, float(template_row[col]))

if st.button("Analyze Transaction"):

    input_df = pd.DataFrame([input_data])

    # 🔥 Create Balance_Difference for prediction
    balance_cols = [col for col in input_df.columns if "Balance" in col]

    if len(balance_cols) >= 2:
        input_df["Balance_Difference"] = (
            input_df[balance_cols[0]] -
            input_df[balance_cols[1]]
        )

    probability = model.predict_proba(input_df)[0][1]

    prediction = 1 if probability > 0.35 else 0

    st.markdown("### Result")

    if prediction == 1:
        st.error(f"⚠ Fraud Detected (Risk Score: {probability*100:.2f}%)")
    else:
        st.success(f"✅ Legitimate Transaction (Risk Score: {probability*100:.2f}%)")
