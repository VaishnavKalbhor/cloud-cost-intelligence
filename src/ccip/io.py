"""Read processed tables regardless of which engine wrote them."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from ccip import config

DATE_COLUMNS = {"charge_date", "billing_month", "month", "first_seen", "last_seen", "ds",
                "created_date", "decommissioned_date", "start_date", "end_date", "cutoff"}  # fmt: skip


def normalise_dates(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns.intersection(list(DATE_COLUMNS)):
        df[col] = pd.to_datetime(df[col])
    return df


def read_table(name: str, processed_dir: Path | None = None) -> pd.DataFrame:
    path = Path(processed_dir or config.PROCESSED_DIR) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `ccip pipeline` first")
    return normalise_dates(pd.read_parquet(path))


def write_table(df: pd.DataFrame, name: str, processed_dir: Path | None = None) -> Path:
    out = Path(processed_dir or config.PROCESSED_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.parquet"
    if path.is_dir():  # left over from a Spark run
        shutil.rmtree(path)
    df.to_parquet(path, index=False)
    return path
