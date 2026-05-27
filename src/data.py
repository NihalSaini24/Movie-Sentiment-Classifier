"""IMDB dataset loader.

The IMDB 50k movie review dataset is the standard sentiment-analysis benchmark:
25,000 training reviews + 25,000 test reviews, balanced 50/50 positive/negative.

We use HuggingFace `datasets`, which handles download + caching automatically.
The first call downloads ~80MB; subsequent calls hit the local cache.
"""

from __future__ import annotations

import os
from pathlib import Path

# Pin the HuggingFace cache to ./data so it lives with the project (and is gitignored).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data"
os.environ.setdefault("HF_DATASETS_CACHE", str(CACHE_DIR))

from datasets import load_dataset  # noqa: E402 — must come after env var


def load_imdb() -> tuple[list[str], list[int], list[str], list[int]]:
    """Return (train_texts, train_labels, test_texts, test_labels).

    Labels: 0 = negative, 1 = positive.
    """
    ds = load_dataset("stanfordnlp/imdb", cache_dir=str(CACHE_DIR))
    train = ds["train"]
    test = ds["test"]
    return (
        list(train["text"]),
        list(train["label"]),
        list(test["text"]),
        list(test["label"]),
    )


LABEL_NAMES = {0: "negative", 1: "positive"}
