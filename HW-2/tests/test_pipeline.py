import pickle
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]


def build_test_pipeline():
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC),
        ("category", categorical_pipeline, CATEGORICAL)
    ], remainder="drop")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(n_estimators=10, random_state=42))
    ])


def test_pipeline_predict_count(small_df):
    X = small_df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = small_df["price"]
    pipe = build_test_pipeline()
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(X)
    assert preds.shape == (len(X),)


def test_pipeline_save_load(small_df, tmp_path):
    X = small_df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = small_df["price"]
    pipe = build_test_pipeline()
    pipe.fit(X, y)

    path = tmp_path / "model.pkl"
    with path.open("wb") as f:
        pickle.dump(pipe, f)

    with path.open("rb") as f:
        loaded = pickle.load(f)

    np.testing.assert_array_equal(pipe.predict(X), loaded.predict(X))