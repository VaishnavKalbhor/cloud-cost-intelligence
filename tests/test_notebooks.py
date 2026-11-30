"""Databricks notebooks: syntax and source-format check only. Execution is covered by
scripts/run_notebooks_locally.py (stubbed runtime - not equivalent to a real workspace)."""

import py_compile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("nb", sorted((REPO / "notebooks").glob("*.py")), ids=lambda p: p.name)
def test_notebooks_compile(nb):
    py_compile.compile(str(nb), doraise=True)
    assert nb.read_text().startswith("# Databricks notebook source")
