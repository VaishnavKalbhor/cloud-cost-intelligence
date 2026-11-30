import os

import pandas as pd
import pytest

os.environ.setdefault("CCIP_DISABLE_MLFLOW", "1")


@pytest.fixture(scope="session")
def dataset():
    from ccip.data.synthetic import generate

    return generate(start="2024-11-01", end="2026-02-28", seed=7, n_anomalies=6)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory, dataset):
    d = tmp_path_factory.mktemp("raw")
    dataset.write_csv(d / "raw", d / "labels")
    return d / "raw"


@pytest.fixture(scope="session")
def pandas_outputs(raw_dir):
    from ccip.pipeline import pandas_pipeline

    bronze = pandas_pipeline.build_bronze(raw_dir)
    silver, dq = pandas_pipeline.build_silver(bronze)
    gold = pandas_pipeline.build_gold(silver)
    return bronze, silver, gold, dq


@pytest.fixture()
def weekly_series():
    """Synthetic daily series: trend + weekly pattern + small noise."""
    import numpy as np

    idx = pd.date_range("2024-01-01", periods=500, freq="D")
    rng = np.random.default_rng(0)
    weekly = np.where(idx.dayofweek >= 5, 0.7, 1.0)
    values = (1000 + np.arange(500) * 1.5) * weekly * rng.normal(1, 0.01, 500)
    return pd.Series(values, index=idx)
