import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import make_demo_data, prepare_data
from src.modeling import train_and_compare, predict_one, get_feature_importance

st.set_page_config(page_title="House Price AI", page_icon="🏡", layout="wide")

st.title("🏡 House Price Prediction & Analytics")
st.caption("End-to-end Machine Learning web application | Python • Scikit-learn • Streamlit")

REQUIRED = [
    "area_sqft", "bedrooms", "bathrooms", "stories", "parking",
    "age_years", "location", "furnishing_status", "price"
]

with st.sidebar:
    st.header("⚙️ Project controls")
    source = st.radio("Dataset source", ["Built-in demo dataset", "Upload CSV"])
    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload housing CSV", type=["csv"])
    st.markdown("---")
    st.markdown("**Required columns**")
    st.code(", ".join(REQUIRED), language="text")
    st.caption("The target column must be named `price`.")

@st.cache_data
def load_demo():
    return make_demo_data()

@st.cache_data
def read_upload(file_bytes):
    import io
    return pd.read_csv(io.BytesIO(file_bytes))

if source == "Built-in demo dataset":
    raw_df = load_demo()
    dataset_label = "Synthetic demo dataset"
else:
    if uploaded is None:
        st.info("Upload a CSV file with the required columns to begin. You can use the demo dataset meanwhile.")
        raw_df = load_demo()
        dataset_label = "Synthetic demo dataset (temporary preview)"
    else:
        try:
            raw_df = read_upload(uploaded.getvalue())
            dataset_label = uploaded.name
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()

try:
    df = prepare_data(raw_df, REQUIRED)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if len(df) < 30:
    st.error("Please provide at least 30 valid rows for a meaningful train/test evaluation.")
    st.stop()

with st.spinner("Training and evaluating models..."):
    results, X_train, X_test, y_train, y_test = train_and_compare(df)

best_name = results.iloc[0]["Model"]
best_model = results.iloc[0]["Estimator"]
predictions = best_model.predict(X_test)
metrics = results.iloc[0]

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🔍 Data Analysis", "🤖 Model Performance",
    "🏠 Predict Price", "📘 Project Guide"
])

with tab1:
    st.subheader("Dataset overview")
    st.caption(f"Source: {dataset_label} | Rows: {len(df):,}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Properties", f"{len(df):,}")
    c2.metric("Average price", f"{df['price'].mean():,.0f}")
    c3.metric("Median price", f"{df['price'].median():,.0f}")
    c4.metric("Best model", best_name)
    st.markdown("#### Preview")
    st.dataframe(df.head(12), use_container_width=True)
    st.markdown("#### Target price distribution")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df["price"], kde=True, ax=ax)
    ax.set_xlabel("House price (dataset currency)")
    ax.set_ylabel("Number of properties")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.subheader("Exploratory Data Analysis")
    left, right = st.columns(2)
    with left:
        st.markdown("**Price by location**")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df, x="location", y="price", ax=ax)
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Area vs price**")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(data=df, x="area_sqft", y="price", hue="location", alpha=.7, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Numeric feature correlation**")
    numeric = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Missing values**")
    missing = raw_df.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing, use_container_width=True)

with tab3:
    st.subheader("Model comparison")
    display_results = results[["Model", "MAE", "RMSE", "R2"]].copy()
    st.dataframe(display_results.style.format({"MAE":"{:,.2f}", "RMSE":"{:,.2f}", "R2":"{:.3f}"}),
                 use_container_width=True)
    st.success(f"Best model by lowest RMSE: {best_name}")
    a, b, c = st.columns(3)
    a.metric("MAE", f"{metrics['MAE']:,.2f}")
    b.metric("RMSE", f"{metrics['RMSE']:,.2f}")
    c.metric("R²", f"{metrics['R2']:.3f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=display_results, x="Model", y="RMSE", ax=ax)
    ax.set_title("RMSE comparison (lower is better)")
    ax.tick_params(axis="x", rotation=15)
    st.pyplot(fig)
    plt.close(fig)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, predictions, alpha=.7)
        low = min(float(y_test.min()), float(np.min(predictions)))
        high = max(float(y_test.max()), float(np.max(predictions)))
        ax.plot([low, high], [low, high], "r--")
        ax.set_xlabel("Actual price")
        ax.set_ylabel("Predicted price")
        ax.set_title("Actual vs predicted")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        residuals = y_test.to_numpy() - predictions
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.histplot(residuals, kde=True, ax=ax)
        ax.set_title("Prediction residual distribution")
        ax.set_xlabel("Actual − predicted")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Feature importance / model coefficients**")
    importance = get_feature_importance(best_model, X_train.columns)
    if importance is not None and not importance.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(data=importance.head(15), x="Importance", y="Feature", ax=ax)
        ax.set_title(f"Top features — {best_name}")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Feature importance is not available for this model.")

with tab4:
    st.subheader("Estimate a property's price")
    st.write("Enter property details. The selected best model will generate an estimate.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        area = c1.number_input("Built-up area (sq ft)", min_value=100, max_value=20000, value=1200, step=50)
        bedrooms = c2.number_input("Bedrooms", min_value=1, max_value=15, value=3)
        bathrooms = c3.number_input("Bathrooms", min_value=1, max_value=10, value=2)
        c4, c5, c6 = st.columns(3)
        stories = c4.number_input("Stories", min_value=1, max_value=10, value=1)
        parking = c5.number_input("Parking spaces", min_value=0, max_value=10, value=1)
        age = c6.number_input("Property age (years)", min_value=0, max_value=150, value=5)
        c7, c8 = st.columns(2)
        locations = sorted(df["location"].astype(str).unique().tolist())
        location = c7.selectbox("Location", locations)
        furnishing = c8.selectbox("Furnishing status", sorted(df["furnishing_status"].astype(str).unique().tolist()))
        submitted = st.form_submit_button("Predict house price", type="primary")

    if submitted:
        row = {
            "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
            "stories": stories, "parking": parking, "age_years": age,
            "location": location, "furnishing_status": furnishing
        }
        estimate = predict_one(best_model, row)
        st.markdown("### Estimated price")
        st.metric("Model estimate", f"{estimate:,.0f}", help="Estimate in the same currency/unit as the training dataset.")
        st.caption("This is a model estimate, not a certified property valuation. Accuracy depends on dataset quality and coverage.")

with tab5:
    st.subheader("How this project works")
    st.markdown("""
    **Problem:** Estimate residential property prices from property characteristics.

    **Machine learning task:** Supervised learning — regression.

    **Input features:** Area, bedrooms, bathrooms, stories, parking, property age, location and furnishing status.

    **Target:** `price`.

    **Pipeline:** CSV/demo data → validation → missing-value imputation → categorical one-hot encoding → train/test split → model training → evaluation → prediction.

    **Algorithms:** Ridge Regression, Random Forest Regressor and Gradient Boosting Regressor.

    **Metrics:**
    - MAE: average absolute prediction error; lower is better.
    - RMSE: penalizes larger errors more strongly; lower is better.
    - R²: proportion of target variance explained; closer to 1 is generally better.

    **Important:** The app uses a held-out test set. For serious deployment, use time/location-aware validation where appropriate, inspect data quality, and monitor prediction error over time.
    """)
    st.markdown("#### Dataset schema")
    st.code("""
area_sqft, bedrooms, bathrooms, stories, parking,
age_years, location, furnishing_status, price
    """)
    st.markdown("#### Model results")
    st.dataframe(display_results, use_container_width=True)
