import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

NUMERIC = ["area_sqft", "bedrooms", "bathrooms", "stories", "parking", "age_years"]
CATEGORICAL = ["location", "furnishing_status"]

def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

def train_and_compare(df):
    X = df[NUMERIC + CATEGORICAL]
    y = df["price"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=2,
            random_state=42
        )
    }
    rows = []
    fitted = {}
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        rows.append({
            "Model": name,
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": rmse,
            "R2": float(r2_score(y_test, pred)),
            "Estimator": pipeline
        })
        fitted[name] = pipeline
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return results, X_train, X_test, y_train, y_test

def predict_one(model, row):
    frame = pd.DataFrame([row], columns=NUMERIC + CATEGORICAL)
    return float(model.predict(frame)[0])

def get_feature_importance(pipeline, original_columns):
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["preprocessor"]
    try:
        names = prep.get_feature_names_out()
    except Exception:
        return None
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
    else:
        return None
    result = pd.DataFrame({"Feature": names, "Importance": values})
    result["Feature"] = result["Feature"].str.replace("numeric__", "", regex=False)
    result["Feature"] = result["Feature"].str.replace("categorical__", "", regex=False)
    return result.sort_values("Importance", ascending=False).reset_index(drop=True)
