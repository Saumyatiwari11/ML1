# House Price Prediction & Analytics Web App

A complete Streamlit + Scikit-learn regression application. It includes dataset validation, preprocessing, model comparison, exploratory charts, feature importance and interactive predictions.

## 1. Features
- Built-in synthetic demo dataset (900 rows)
- Upload your own CSV
- Data preview, summary metrics and EDA
- Missing-value handling and categorical encoding
- Ridge Regression, Random Forest and Gradient Boosting
- MAE, RMSE and R² comparison
- Actual-vs-predicted and residual charts
- Feature importance / coefficient chart
- Interactive house price prediction

## 2. Required CSV columns
Your CSV must contain these exact column names:

`area_sqft, bedrooms, bathrooms, stories, parking, age_years, location, furnishing_status, price`

`price` is the target variable. The remaining columns are model inputs. Keep prices in one consistent currency/unit.

## 3. Run locally
Install Python 3.10 or later.

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## 4. Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload this project.
2. Open Streamlit Community Cloud and connect your GitHub account.
3. Select the repository and `app.py` as the main file.
4. Deploy. Streamlit installs packages from `requirements.txt`.

## 5. Engineering workflow
1. Define the regression problem and target (`price`).
2. Collect and validate property data.
3. Explore distributions, relationships and missing values.
4. Split into training and test sets.
5. Fit imputation, scaling and one-hot encoding only on training data through a Scikit-learn Pipeline.
6. Train candidate regression algorithms.
7. Compare metrics on held-out test data.
8. Use the best model for interactive estimates.
9. Monitor performance when new real-world data becomes available.

## 6. Charts
- Price histogram: target distribution and skew.
- Location boxplot: price differences across areas.
- Area-vs-price scatter plot: relationship between floor area and price.
- Correlation heatmap: numeric relationships.
- RMSE bar chart: compare model errors.
- Actual-vs-predicted scatter: inspect fit quality.
- Residual histogram: inspect error distribution.
- Feature importance: understand influential model inputs.

## 7. Important limitations
- The included demo data is synthetic and must not be used for real property valuation.
- Model scores from synthetic data are demonstration results only.
- A model trained on one city or market may not generalize to another.
- For real deployment, use a representative, current dataset and validate on a holdout set that reflects the intended use.
- The app retrains models when it starts / reruns. For production, consider model versioning, persistence, monitoring and automated tests.

## 8. Suggested improvements
- Add city, locality, property type and transaction date.
- Add cross-validation and hyperparameter tuning.
- Add SHAP explanations.
- Add map-based locality analysis.
- Save trained models and dataset versions.
- Add automated tests and input validation.
