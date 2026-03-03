import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ML Models
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="Real Estate Sale Predictor", layout="wide")
st.title("🏡 Real Estate Sale Amount Predictor")
st.write("Upload your dataset, explore insights, and predict sale price using ML.")

# ----------------------------
# DATA UPLOAD & CLEANING
# ----------------------------
@st.cache_data
def load_and_clean_data(file):
    df = pd.read_csv(file)
    
    # Clean numeric columns
    for col in ['Sales Ratio', 'Assessed Value', 'Sale Amount']:
        if col in df.columns:
            df[col] = df[col].astype(str).replace(',', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if file:
    df = load_and_clean_data(file)
    st.success("Dataset Uploaded Successfully!")
    st.dataframe(df.head())

    # ----------------------------
    # DATA VISUALIZATION
    # ----------------------------
    def visualize_data(df):
        st.header("📊 Data Visualization")
        
        if 'Assessed Value' in df.columns:
            st.subheader("Distribution of Assessed Value")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.histplot(df['Assessed Value'], kde=True, ax=ax)
            st.pyplot(fig)

        if 'Assessed Value' in df.columns and 'Sale Amount' in df.columns:
            st.subheader("Assessed Value vs Sale Amount")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.scatterplot(x=df['Assessed Value'], y=df['Sale Amount'], ax=ax)
            st.pyplot(fig)

        st.subheader("Correlation Heatmap")
        numeric_df = df.select_dtypes(include=['int64', 'float64'])
        if len(numeric_df.columns) > 1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        if 'Town' in df.columns:
            st.subheader("Town Frequency")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.countplot(x=df['Town'], order=df['Town'].value_counts().index, ax=ax)
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)

    visualize_data(df)

    # ----------------------------
    # MACHINE LEARNING TRAINING (UPDATED WITH MODEL COMPARISON)
    # ----------------------------
    st.header("🤖 Train Machine Learning Models")

    required_cols = ['List Year', 'Town', 'Assessed Value', 'Sales Ratio',
                     'Property Type', 'Residential Type', 'Non Use Code',
                     'Assessor Remarks', 'OPM remarks', 'Record_Year', 'Record_Month']

    # Ensure missing columns exist
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0 if col in ['Record_Year', 'Record_Month', 'List Year'] else 'Missing'

    available_cols = required_cols.copy()

    if 'Sale Amount' not in df.columns:
        st.error("❌ 'Sale Amount' column not found in dataset!")
    else:
        X = df[available_cols].copy()
        y = df['Sale Amount']

        mask = y.notna()
        X = X.loc[mask]
        y = y.loc[mask]

        # Remove high-cardinality columns
        drop_cols = ['Assessor Remarks', 'OPM remarks']
        X = X.drop(columns=drop_cols)
        available_cols = [c for c in available_cols if c not in drop_cols]

        # Limit rows
        if len(X) > 6000:
            X = X.sample(6000, random_state=42)
            y = y.loc[X.index]

        # Cat & numeric
        cat_cols = [c for c in available_cols if X[c].dtype == 'object']
        num_cols = [c for c in available_cols if X[c].dtype != 'object']

        for col in cat_cols:
            X[col] = X[col].fillna("Missing").astype(str)

        for col in num_cols:
            X[col] = X[col].fillna(0)

        preprocess = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True, max_categories=50), cat_cols),
            ('num', 'passthrough', num_cols)
        ])

        # Models
        models = {
            "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=15, n_jobs=-1, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "XGBoost": xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                tree_method='hist'
            )
        }

        results = {}
        trained_pipelines = {}

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        st.subheader("🛠 Training Models...")

        for name, model in models.items():
            pipeline = Pipeline([('preprocess', preprocess), ('model', model)])

            with st.spinner(f"Training {name}..."):
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            results[name] = [r2, mae, rmse]
            trained_pipelines[name] = pipeline

        # Results table
        st.subheader("📊 Model Comparison")
        results_df = pd.DataFrame(results, index=["R2 Score", "MAE", "RMSE"]).T
        st.dataframe(results_df.style.highlight_max(color="lightgreen", axis=0))

        # Best model
        best_model_name = results_df['R2 Score'].idxmax()
        best_pipeline = trained_pipelines[best_model_name]

        st.success(f"🏆 Best Model: **{best_model_name}**")

        # ----------------------------
        # PREDICTION FORM
        # ----------------------------
        st.header("📌 Predict Sale Amount")
        st.write(f"Using **{best_model_name}**")

        inputs = {}
        for col in available_cols:
            if col in cat_cols:
                inputs[col] = st.selectbox(col, sorted(X[col].unique()))
            else:
                inputs[col] = st.number_input(
                    col,
                    value=float(X[col].mean())
                )

        if st.button("Predict Sale Amount"):
            sample = pd.DataFrame([inputs])
            for col in cat_cols:
                sample[col] = sample[col].astype(str)

            result = best_pipeline.predict(sample)[0]
            st.success(f"🏠 Predicted Sale Amount: **₹ {result:,.2f}**")
