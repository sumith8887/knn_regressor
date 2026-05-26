import pandas as pd
import streamlit as st
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Tip Prediction App", page_icon="💡", layout="wide")

st.title("💡 Tip Prediction using KNN Regressor")
st.caption("A Streamlit app for the Tips dataset")

# Target column
TARGET_COL = "tip"

# Features
NUMERIC_FEATURES = ["total_bill", "size"]
CATEGORICAL_FEATURES = ["sex", "smoker", "day", "time"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

@st.cache_data
def load_data():
    """
    Load dataset automatically
    """

    file_path = "data/tip.csv"

    if Path(file_path).exists():
        df = pd.read_csv(file_path)
        df.columns = [c.strip() for c in df.columns]
        return df

    return None


@st.cache_resource
def train_model(df):
    """
    Train KNN Regressor model
    """
    
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Numeric pipeline
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # Categorical pipeline
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )

    # Final pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("knn", KNeighborsRegressor(
                n_neighbors=5,
                weights="distance"
            ))
        ]
    )

    # Train
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Metrics
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions)
    }

    return model, metrics


# Load dataset
df = load_data()

if df is None:
    st.error("Dataset file not found!")
    st.stop()

# Train model
model, metrics = train_model(df)

# =========================
# DATASET PREVIEW
# =========================

st.subheader("Dataset Preview")
st.dataframe(df.head())

# =========================
# MODEL METRICS
# =========================

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE", round(metrics["MAE"], 3))

with col2:
    st.metric("RMSE", round(metrics["RMSE"], 3))

with col3:
    st.metric("R² Score", round(metrics["R2"], 3))

# =========================
# USER INPUT
# =========================

st.divider()
st.subheader("Predict Tip")

c1, c2 = st.columns(2)

with c1:
    total_bill = st.number_input(
        "Total Bill",
        min_value=0.0,
        value=20.0,
        step=0.01
    )

    size = st.number_input(
        "Party Size",
        min_value=1,
        value=2,
        step=1
    )

    sex = st.selectbox(
        "Sex",
        options=df["sex"].unique()
    )

with c2:
    smoker = st.selectbox(
        "Smoker",
        options=df["smoker"].unique()
    )

    day = st.selectbox(
        "Day",
        options=df["day"].unique()
    )

    time = st.selectbox(
        "Time",
        options=df["time"].unique()
    )

# Input dataframe
input_df = pd.DataFrame(
    [[
        total_bill,
        size,
        sex,
        smoker,
        day,
        time
    ]],
    columns=ALL_FEATURES
)

# Prediction button
if st.button("Predict Tip"):

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Tip Amount: ${prediction:.2f}")

st.caption(
    "This app uses KNN Regressor to predict tip amount."
)