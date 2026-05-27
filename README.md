# Movie Sentiment Classifier

Three approaches to classifying movie reviews as positive or negative, all
trained on the IMDB 50k dataset and served through a single Streamlit app
so you can compare them side by side.

| Phase | Model                          | Status         | Test accuracy          |
|-------|--------------------------------|----------------|------------------------|
| 1     | TF-IDF + Logistic Regression   | ✅ done        | 89.98%                 |
| 2     | PyTorch LSTM (from scratch)    | ✅ done        | 82.90%                 |
| 3     | DistilBERT fine-tune (HF)      | ✅ done        | 91.45%                 |

The LSTM scoring *lower* than the classical baseline isn't a bug — it's the
lesson. Without pretrained word embeddings, the LSTM has to learn word
meanings from scratch using only 22.5k labeled reviews. TF-IDF +
LogReg sidesteps that problem entirely. DistilBERT (Phase 3) finally
leapfrogs both because it starts from pretrained weights — most of what
the model needs to know is already there, fine-tuning just specializes it.

### Where each model shines

Compare predictions in the Streamlit app. The "not bad" idiom is the
clearest illustration:

| review | classical | LSTM | DistilBERT |
|---|---|---|---|
| `"Not bad! Actually pretty enjoyable."` | ❌ neg 70% | ✅ pos 79% | ✅ pos 98% |

TF-IDF treats words as independent; "not" and "bad" are both negative
signals → wrong. LSTM reads in order and learns "not bad" → right but
uncertain. DistilBERT already knew "not bad" is a positive idiom from
pretraining → right and very confident.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(Uncomment Phase 2 / Phase 3 lines in `requirements.txt` before installing
the dependencies for those phases.)

## Train a model

```bash
python train.py classical      # Phase 1
# python train.py neural       # Phase 2 (not yet built)
# python train.py transformer  # Phase 3 (not yet built)
```

The IMDB dataset (~80MB) downloads on first run into `data/`. Trained
models land in `models/`.

## Launch the web app

```bash
streamlit run app.py
```

Then open http://localhost:8501. The dropdown lists whichever models you've
trained — paste a review and hit Predict.

## What each piece does

- **`src/data.py`** — Downloads IMDB via HuggingFace `datasets`, returns
  train/test lists.
- **`src/classical.py`** — Phase 1: TF-IDF vectorizer + Logistic
  Regression in a sklearn `Pipeline`, persisted with `joblib`.
- **`src/predict.py`** — Single front door used by the app and any script
  that wants a prediction. Phases plug in here.
- **`train.py`** — CLI that dispatches to a phase's `train_and_save()`.
- **`app.py`** — Streamlit UI; reads `models/` to decide which dropdown
  options to show.
