import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import pytest

os.environ.setdefault("MODEL_DIR", tempfile.mkdtemp(prefix="mlops_model_"))
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DOCKER_DIR = PROJECT_ROOT / "docker"
for p in (str(PROJECT_ROOT), str(DOCKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

@pytest.fixture
def small_df():
    """Маленький DataFrame с теми же колонками, что и data/train.csv."""
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5],
        "snapshot_date": ["2026-01-01"] * 5,
        "latitude": [51.5, 51.6, 51.7, 51.8, 51.9],
        "longitude": [-0.1, -0.2, -0.3, -0.4, -0.5],
        "accommodates": [2, 4, 3, 2, 5],
        "bathrooms": [1.0, 2.0, 1.0, 1.0, 2.0],
        "bedrooms": [1.0, 2.0, 1.0, 1.0, 2.0],
        "beds": [1.0, 2.0, 2.0, 1.0, 3.0],
        "minimum_nights": [4.0, 2.0, 3.0, 5.0, 2.0],
        "neighbourhood_cleansed": ["A", "B", "A", "C", "B"],
        "property_type": ["Entire rental unit", "Entire home", "Entire rental unit",
                          "Private room", "Entire home"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Entire home/apt",
                      "Private room", "Entire home/apt"],
        "price": [100.0, 200.0, 150.0, 80.0, 250.0],
    })