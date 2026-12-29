import numpy as np
import pandas as pd

def make_demo_data(n=900, random_state=42):
    """Create a reproducible synthetic housing dataset for app demonstration."""
    rng = np.random.default_rng(random_state)
    locations = np.array(["Central", "Suburban", "Outskirts", "Riverside"])
    furnishing = np.array(["Unfurnished", "Semi-furnished", "Furnished"])
    area = rng.integers(450, 3200, n)
    bedrooms = np.clip(np.round(area / 450 + rng.normal(0, .7, n)), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, 5)
    stories = rng.integers(1, 4, n)
    parking = rng.integers(0, 4, n)
    age = rng.integers(0, 45, n)
    location = rng.choice(locations, n, p=[.25, .4, .2, .15])
    furnishing_status = rng.choice(furnishing, n, p=[.3, .45, .25])
    loc_effect = pd.Series(location).map({
        "Central": 1800000, "Suburban": 850000,
        "Outskirts": 300000, "Riverside": 1400000
    }).to_numpy()
    furn_effect = pd.Series(furnishing_status).map({
        "Unfurnished": 0, "Semi-furnished": 250000, "Furnished": 500000
    }).to_numpy()
    noise = rng.normal(0, 350000, n)
    price = (
        1800000 + area * 4200 + bedrooms * 180000 + bathrooms * 130000
        + stories * 90000 + parking * 110000 - age * 22000
        + loc_effect + furn_effect + noise
    )
    price = np.maximum(price, 500000)
    return pd.DataFrame({
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "stories": stories, "parking": parking, "age_years": age,
        "location": location, "furnishing_status": furnishing_status,
        "price": np.round(price, 0)
    })

def prepare_data(df, required_columns):
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    data = df[required_columns].copy()
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    data = data.dropna(subset=["price"])
    if data.empty:
        raise ValueError("No valid numeric target values found in the `price` column.")
    for col in ["area_sqft", "bedrooms", "bathrooms", "stories", "parking", "age_years"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ["location", "furnishing_status"]:
        data[col] = data[col].fillna("Unknown").astype(str)
    data = data.replace([np.inf, -np.inf], np.nan)
    return data.reset_index(drop=True)
