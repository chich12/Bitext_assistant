"""Bitext HF dataset loader (single process-wide cache via `lru_cache`)."""

from __future__ import annotations

from functools import lru_cache

from datasets import Dataset, DatasetDict, load_dataset

HF_DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"


@lru_cache(maxsize=1)
def load_bitext_train() -> Dataset:
    """Download/open the Hugging Face Bitext CSV once and return the primary split."""

    raw: DatasetDict = load_dataset(HF_DATASET_ID)
    if "train" in raw:
        return raw["train"]
    raise ValueError(f"Unexpected DatasetDict splits for {HF_DATASET_ID}: {sorted(raw.keys())}")
