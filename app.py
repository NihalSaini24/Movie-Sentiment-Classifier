"""Streamlit web app for the sentiment classifier.

Run with:
  streamlit run app.py

The dropdown lets you pick which trained model to use. Phase 2 and Phase 3
options appear once their models are trained.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.predict import predict

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_FILES = {
    "classical": "classical.joblib",
    "neural": "neural.pt",
    "transformer": "transformer/config.json",  # presence of config.json means HF artifacts are saved
}


def available_models() -> list[str]:
    return [name for name, fname in MODEL_FILES.items() if (MODELS_DIR / fname).exists()]


st.set_page_config(page_title="Movie Sentiment Classifier", page_icon="🎬")
st.title("Movie Sentiment Classifier")
st.caption("Paste a review and see whether each trained model thinks it's positive or negative.")

models = available_models()
if not models:
    st.warning(
        "No trained models yet. Train one with:\n\n"
        "```\npython train.py classical\n```"
    )
    st.stop()

model_name = st.selectbox("Model", models, index=0)

example = (
    "An astonishing film. The pacing was deliberate, the cinematography luminous, "
    "and every performance felt lived-in. I'll be thinking about it for weeks."
)
text = st.text_area("Review", value=example, height=180)

if st.button("Predict", type="primary"):
    if not text.strip():
        st.error("Please enter a review.")
    else:
        with st.spinner("Predicting..."):
            result = predict(text, model_name=model_name)
        label = result["label_name"]
        conf = result["confidence"]
        if label == "positive":
            st.success(f"**Positive**  •  confidence {conf:.1%}")
        else:
            st.error(f"**Negative**  •  confidence {conf:.1%}")
        st.progress(conf)
