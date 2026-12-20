import io
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest
from train import read_s3_csv


def test_read_s3_csv_mock():
    """read_s3_csv читает CSV из S3 (boto3 замокан)."""
    csv_content = b"a,b\n1,2\n3,4\n"
    mock_client = MagicMock()
    mock_client.get_object.return_value = {"Body": io.BytesIO(csv_content)}

    with patch("train.boto3.client", return_value=mock_client):
        df = read_s3_csv("bucket", "key")

    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2
    assert df["a"].tolist() == [1, 3]