"""Unified prediction interface.

Each phase (classical / neural / transformer) exposes its own predict()
function. This module is the single front door the Streamlit app and CLI
use, so we can swap or compare models without touching the UI code.

As Phase 2 and Phase 3 land, register their predict functions in MODELS.
"""

from __future__ import annotations

from .data import LABEL_NAMES

# Lazy imports so a missing phase (e.g. torch not installed) doesn't break
# the others.

def _classical_predict(text: str):
    from . import classical
    return classical.predict(text)


def _neural_predict(text: str):
    from . import neural  # noqa: F401 — Phase 2, will exist later
    return neural.predict(text)


def _transformer_predict(text: str):
    from . import transformer  # noqa: F401 — Phase 3, will exist later
    return transformer.predict(text)


MODELS = {
    "classical": _classical_predict,
    "neural": _neural_predict,
    "transformer": _transformer_predict,
}


def predict(text: str, model_name: str = "classical") -> dict:
    """Return a result dict: {label_id, label_name, confidence}."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model {model_name!r}. Choose from {list(MODELS)}.")
    label_id, confidence = MODELS[model_name](text)
    return {
        "label_id": label_id,
        "label_name": LABEL_NAMES[label_id],
        "confidence": confidence,
    }
