import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="OTT Subscription Churn Prediction Project", page_icon="🤖", layout="wide")
st.title("🤖 OTT Subscription Churn Prediction Project")
st.write("Upload a labelled CSV, choose the column to predict, train models, and make predictions.")

if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
    st.session_state.feature_columns = None
    st.session_state.target_column = None
    st.session_state.task = None
    st.session_state.metrics = None

uploaded = st.file_uploader("1. Upload training dataset (CSV)", type=["csv"])
if uploaded:
    try:
        df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
        with st.expander("Preview dataset"):
            st.dataframe(df.head(20), use_container_width=True)
            st.write("Missing values per column")
            st.dataframe(df.isna().sum().rename("Missing values"))
        target = st.selectbox("2. Select the target column (what should the model predict?)", df.columns)
        task = st.radio("3. Prediction type", ["Classification", "Regression"],
                        help="Classification predicts categories (e.g. Yes/No). Regression predicts numbers (e.g. price).")
        feature_options = [c for c in df.columns if c != target]
        features = st.multiselect("4. Select input features", feature_options, default=feature_options)
        test_size = st.slider("Test data percentage", 10, 40, 20, 5)
        if st.button("🚀 Train and compare models", type="primary"):
            work = df[features + [target]].copy()
            work = work.dropna(subset=[target])
            X = work[features]
            y = work[target]
            if len(features) == 0:
                st.error("Select at least one input feature.")
                st.stop()
            if len(work) < 10:
                st.error("Please upload at least 10 labelled rows.")
                st.stop()
            if task == "Classification" and y.nunique() < 2:
                st.error("Classification needs at least two target classes.")
                st.stop()
            if task == "Classification":
                counts = y.value_counts()
                stratify = y if counts.min() >= 2 and int(len(y)*test_size/100) >= y.nunique() else None
            else:
                stratify = None
            numeric = X.select_dtypes(include=np.number).columns.tolist()
            categorical = [c for c in features if c not in numeric]
            preprocessor = ColumnTransformer([
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("scale", StandardScaler())]), numeric),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
            ])
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size/100, random_state=42, stratify=stratify)
            if task == "Classification":
                candidates = {
                    "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
                    "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
                    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced"),
                    "KNN": KNeighborsClassifier(n_neighbors=max(1, min(5, len(X_train))))
                }
            else:
                candidates = {
                    "Linear Regression": LinearRegression(),
                    "Decision Tree": DecisionTreeRegressor(random_state=42),
                    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42)
                }
            results, fitted = [], {}
            for name, estimator in candidates.items():
                pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
                try:
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                    fitted[name] = pipe
                    if task == "Classification":
                        results.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                                        "Precision (weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
                                        "Recall (weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
                                        "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0)})
                    else:
                        results.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                                        "RMSE": mean_squared_error(y_test, pred)**0.5,
                                        "R2": r2_score(y_test, pred) if len(y_test)>1 else np.nan})
                except Exception as e:
                    st.warning(f"{name} could not be trained: {e}")
            if not results:
                st.error("No model could be trained. Check your data and target column.")
                st.stop()
            metrics = pd.DataFrame(results)
            score_col = "F1 (weighted)" if task == "Classification" else "RMSE"
            best_name = metrics.sort_values(score_col, ascending=(task=="Regression")).iloc[0]["Model"]
            st.session_state.trained_model = fitted[best_name]
            st.session_state.feature_columns = features
            st.session_state.target_column = target
            st.session_state.task = task
            st.session_state.metrics = metrics
            st.session_state.best_name = best_name
            st.session_state.class_labels = sorted(y.astype(str).unique().tolist()) if task=="Classification" else []
            st.session_state.sample_values = X.median(numeric_only=True).to_dict()
            st.success(f"Training complete. Best model: {best_name}")
    except Exception as e:
        st.error(f"Could not read/train this dataset: {e}")

if st.session_state.trained_model is not None:
    st.divider()
    st.header("📊 Model evaluation")
    st.dataframe(st.session_state.metrics, use_container_width=True)
    st.metric("Selected model", st.session_state.best_name)
    st.caption("Classification selects the highest weighted F1. Regression selects the lowest RMSE.")
    st.header("🔮 Make predictions")
    st.write(f"Model expects these columns: {', '.join(st.session_state.feature_columns)}")
    batch = st.file_uploader("Upload a new CSV to predict many rows (same feature columns)", type=["csv"], key="batch")
    if batch:
        new_data = pd.read_csv(batch)
        missing = [c for c in st.session_state.feature_columns if c not in new_data.columns]
        if missing:
            st.error(f"New file is missing required columns: {missing}")
        else:
            preds = st.session_state.trained_model.predict(new_data[st.session_state.feature_columns])
            output = new_data.copy()
            output["Predicted_" + st.session_state.target_column] = preds
            if st.session_state.task == "Classification" and hasattr(st.session_state.trained_model, "predict_proba"):
                try:
                    probs = st.session_state.trained_model.predict_proba(new_data[st.session_state.feature_columns])
                    output["Prediction_Confidence"] = probs.max(axis=1).round(4)
                except Exception:
                    pass
            st.dataframe(output.head(100), use_container_width=True)
            st.download_button("Download predictions CSV", output.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
    st.subheader("Single-row prediction")
    with st.form("single_prediction"):
        values = {}
        training_df = df if "df" in globals() else None
        for col in st.session_state.feature_columns:
            if training_df is not None and col in training_df.columns and (
                training_df[col].dtype == "object" or str(training_df[col].dtype) == "category"):
                opts = training_df[col].dropna().astype(str).unique().tolist()
                values[col] = st.selectbox(col, opts, key="single_"+col)
            elif training_df is not None and col in training_df.columns:
                vals = pd.to_numeric(training_df[col], errors="coerce").dropna()
                default = float(vals.median()) if len(vals) else 0.0
                values[col] = st.number_input(col, value=default, key="single_"+col)
            else:
                values[col] = st.text_input(col, key="single_"+col)
        submitted = st.form_submit_button("Predict")
    if submitted:
        result = st.session_state.trained_model.predict(pd.DataFrame([values])[st.session_state.feature_columns])[0]
        st.success(f"Predicted {st.session_state.target_column}: {result}")
else:
    st.info("Start by uploading a labelled CSV and selecting its target column.")
st.caption("Important: This app supports tabular supervised learning. Your training CSV must contain the answer/target column. Predictions are only as reliable as the data and evaluation.")
