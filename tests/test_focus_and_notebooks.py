import json
import py_compile
from pathlib import Path

import pandas as pd
import pytest

from ccip.ingestion.focus import adapt_focus

REPO = Path(__file__).resolve().parents[1]


def test_focus_adapter_rolls_up_hourly_rows():
    raw = pd.DataFrame(
        {
            "ChargePeriodStart": [
                "2024-09-01T00:00:00Z",
                "2024-09-01T01:00:00Z",
                "2024-09-02T00:00:00Z",
            ],
            "ChargeCategory": ["Usage", "Usage", "Usage"],
            "ServiceName": ["Virtual Machines"] * 3,
            "ServiceProviderName": ["Microsoft"] * 3,
            "ResourceId": ["vm-1"] * 3,
            "BilledCost": [1.0, 2.0, 4.0],
            "BillingCurrency": ["USD"] * 3,
            "Tags": [json.dumps({"team": "Data"})] * 3,
        }
    )
    billing, resources = adapt_focus(raw)
    assert list(billing["BilledCost"]) == [3.0, 4.0]
    assert billing["ProviderName"].iloc[0] == "Microsoft"
    assert resources.loc[0, "department"] == "Data"


def test_focus_adapter_rejects_non_focus():
    with pytest.raises(ValueError):
        adapt_focus(pd.DataFrame({"foo": [1]}))


@pytest.mark.parametrize("nb", sorted((REPO / "notebooks").glob("*.py")), ids=lambda p: p.name)
def test_notebooks_compile(nb):
    py_compile.compile(str(nb), doraise=True)
    assert nb.read_text().startswith("# Databricks notebook source")
