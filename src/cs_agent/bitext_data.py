"""Bitext HF dataset loader and SQLite DB builder (process-wide caches via `lru_cache`)."""

from __future__ import annotations

import sqlite3
from functools import lru_cache

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

HF_DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# SQLite table exposed to query_dataset tool.
BITEXT_TABLE = "bitext"


@lru_cache(maxsize=1)
def load_bitext_train() -> Dataset:
    """Download/open the Hugging Face Bitext CSV once and return the primary split."""

    raw: DatasetDict = load_dataset(HF_DATASET_ID)
    if "train" in raw:
        return raw["train"]
    raise ValueError(f"Unexpected DatasetDict splits for {HF_DATASET_ID}: {sorted(raw.keys())}")


# FIXME: rename instruction to request

@lru_cache(maxsize=1)
def get_sqlite_conn() -> sqlite3.Connection:
    """Load Bitext into an in-memory SQLite DB and return a cached connection.

    Uses direct executemany to avoid the pandas 2.x deprecation of raw sqlite3
    connections in to_sql. Built once per process; read-only enforcement is handled
    by the query_dataset tool (SELECT-only regex guard).

    Table: bitext
    Columns (raw HF names): flags, instruction, response, category, intent
    """
    ds = load_bitext_train()
    df: pd.DataFrame = ds.to_pandas()

    conn = sqlite3.connect(":memory:", check_same_thread=False)

    col_defs = ", ".join(f'"{c}" TEXT' for c in df.columns)
    conn.execute(f"CREATE TABLE {BITEXT_TABLE} ({col_defs})")

    placeholders = ", ".join("?" * len(df.columns))
    conn.executemany(
        f"INSERT INTO {BITEXT_TABLE} VALUES ({placeholders})",
        df.itertuples(index=False, name=None),
    )
    conn.commit()
    return conn
