# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project intent

Educational sentiment classifier for IMDB movie reviews, built in three
escalating phases so the same problem is solved with classical ML, a
neural net from scratch, and a fine-tuned transformer. All three are
served through one Streamlit app so the user can compare them.

The user is **new to ML** — when writing or modifying ML code, lean toward
inline comments that explain *why* a concept exists (TF-IDF, embeddings,
fine-tuning), not what each line of Python does.

## Phase status

- **Phase 1 — classical (TF-IDF + LogReg):** complete. 89.98% test
  accuracy. Lives in `src/classical.py`. **Retrain after any sklearn
  version bump** — joblib pickles aren't stable across sklearn
  versions. Symptom: `AttributeError: 'LogisticRegression' object has
  no attribute 'multi_class'` (or similar) at `predict_proba` time.
  Fix: `python train.py classical`.
- **Phase 2 — PyTorch LSTM from scratch:** complete. 82.90% test
  accuracy. Lives in `src/neural.py`. Uses train/val/test split: vocab
  built from train only, best checkpoint selected by val acc, test acc
  reported once on that checkpoint. Trains on MPS (Apple GPU) when
  available. Underperforms Phase 1 because word embeddings are learned
  from scratch on 22.5k examples — expected behaviour, not a bug.
- **Phase 3 — DistilBERT fine-tune (HuggingFace):** complete. 91.45%
  test accuracy. `src/transformer.py` uses `Trainer` to fine-tune
  `distilbert-base-uncased` for 2 epochs at LR=2e-5. Same train/val/test
  discipline as Phase 2: stratified val split (via
  `Dataset.cast_column("label", ClassLabel(...))` — bare int columns
  can't be stratified), `load_best_model_at_end=True`, test accuracy
  computed once on the val-selected checkpoint. Trained on MPS in ~2.5h
  (slower than expected; CUDA would be ~5x faster).

  **transformers 5.x API gotchas (we use 5.9):**
  - `Trainer(processing_class=tokenizer, ...)` — `tokenizer=` was renamed.
  - `TrainingArguments(warmup_steps=...)` — `warmup_ratio` is deprecated.
  - Model artifacts save to `models/transformer/` (directory, not a single
    file); app.py checks for `transformer/config.json` to detect presence.
  - Dataset is `stanfordnlp/imdb`, not bare `imdb` (the bare shortcut
    raises `HfUriError` in current `datasets`).

When adding a new phase, register its predict function in
`src/predict.py`'s `MODELS` dict, and add the artifact filename to
`MODEL_FILES` in `app.py` so it shows up in the dropdown automatically.

## Commands

```bash
# Environment (use the venv created at .venv/)
source .venv/bin/activate

# Train (currently only "classical" is wired up)
python train.py classical

# Run the app
streamlit run app.py            # http://localhost:8501

# Quick predict from the CLI
python -c "from src.predict import predict; print(predict('great movie', 'classical'))"
```

There is no test suite yet.

## Architecture

```
                       ┌────────────────────┐
                       │      app.py        │  Streamlit UI
                       │  (model dropdown)  │
                       └─────────┬──────────┘
                                 │
                       ┌─────────▼──────────┐
                       │  src/predict.py    │  unified front door
                       │  MODELS = {        │  routes by model name
                       │   "classical": …,  │  lazy-imports each phase
                       │   "neural": …,     │
                       │   "transformer": …}│
                       └─────────┬──────────┘
                                 │
        ┌────────────────────────┼─────────────────────────┐
        │                        │                         │
┌───────▼────────┐      ┌────────▼─────────┐      ┌────────▼─────────┐
│ src/classical  │      │  src/neural      │      │ src/transformer  │
│ TF-IDF+LogReg  │      │  PyTorch LSTM    │      │  DistilBERT FT   │
│ joblib artifact│      │  (Phase 2)       │      │  (Phase 3)       │
└────────────────┘      └──────────────────┘      └──────────────────┘
        │                        │                         │
        └──────── all read from ─┴──── src/data.py ────────┘
                                  (HuggingFace IMDB loader)
```

Key invariants:

- **`src/data.py`** is the only module that touches the dataset. It pins
  the HF cache to `./data/` via `HF_DATASETS_CACHE`. The IMDB id is
  `stanfordnlp/imdb` — the bare `imdb` shortcut was deprecated by HF and
  now raises `HfUriError`.
- **`src/predict.py`** uses lazy imports so missing optional deps
  (`torch`, `transformers`) don't break the classical path.
- **`app.py`** decides which dropdown options to show by checking
  `models/` for the expected artifact filename — training a new phase is
  the only step needed to expose it in the UI.
- `data/` and `models/` are gitignored; both are regeneratable.

## Conventions

- Use the venv at `.venv/` — system Python isn't expected to have these
  packages.
- Each phase's module should expose at minimum: `train_and_save()` and
  `predict(text) -> (label_id, confidence)`.
- Hyperparameters live as kwargs in `build_pipeline()` / equivalent
  constructors, with comments on what each one trades off.
