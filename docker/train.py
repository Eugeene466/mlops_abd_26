"""Обучение Pipeline и сохранение model.pkl. Запускается в Docker-контейнере."""
import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
import numpy as np
from botocore.exceptions import ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Конфигурация (из переменных окружения)
S3_BUCKET = os.environ.get("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.environ.get("S3_KEY", "prepared/listings.csv")
S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "https://storage.yandexcloud.net")
S3_REGION = os.environ.get("S3_REGION", "ru-central1")

# Путь для сохранения модели
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "model.pkl"

# Чтение из S3
def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        region_name=S3_REGION,
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])

def main():
    df = read_s3_csv(S3_BUCKET, S3_KEY)

    # Удаление выбросов с помощью IQR
    Q1 = df["price"].quantile(0.25)
    Q3 = df["price"].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df = df[(df["price"] >= lower) & (df["price"] <= upper)].copy()

    # Подготовка зависимых и независимых переменных
    X = df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = df["price"]

    numeric_columns = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
    categorical_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Pipeline
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, categorical_columns),
    ], remainder="drop")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)

    # Оценка на test
    pred = pipeline.predict(X_test)
    print(f"Test MAE: {mean_absolute_error(y_test, pred):.2f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.2f}")
    print(f"Test R²: {r2_score(y_test, pred):.3f}")

    # Сохранение модели
    with MODEL_PATH.open("wb") as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена: {MODEL_PATH}")

if __name__ == "__main__":
    main()