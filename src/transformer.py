"""Phase 3 — DistilBERT fine-tune.

The conceptual leap from Phase 2: we don't start from random weights.
DistilBERT was pretrained on Wikipedia + BookCorpus by HuggingFace using
a self-supervised objective (predict masked words). That training gave it
strong, general-purpose representations of English text.

Fine-tuning = take those pretrained weights and continue training on our
specific task (sentiment classification) for a few epochs. Because most
of what the model needs to know is already there, fine-tuning needs:
  - a small learning rate (2e-5 vs Phase 2's 1e-3)
  - few epochs (2-3 vs Phase 2's 8)
  - a small per-class classification head bolted on top

Expected test accuracy: 92-94%.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from datasets import ClassLabel, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .data import load_imdb

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "transformer"

# Hyperparameters. All standard "first try" values for fine-tuning a
# BERT-family model — these are what every tutorial would pick.
MAX_LEN = 256          # truncate longer reviews. 256 captures enough sentiment signal.
BATCH_SIZE = 16        # smaller than Phase 2 because DistilBERT is bigger
EPOCHS = 2             # fine-tuning rarely needs more than 2-3
LR = 2e-5              # 50x smaller than Phase 2: pretrained weights are precious
WEIGHT_DECAY = 0.01    # L2 penalty; small but standard for transformer fine-tuning
WARMUP_RATIO = 0.1     # ramp learning rate up over first 10% of steps
VAL_FRACTION = 0.1
SEED = 42


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def _build_datasets(tokenizer) -> tuple[Dataset, Dataset, Dataset]:
    """Load IMDB, stratified-split train into train/val, tokenize all three."""
    train_x, train_y, test_x, test_y = load_imdb()

    # train_test_split(stratify_by_column=...) requires ClassLabel typing,
    # not a plain integer column — cast before splitting.
    label_feature = ClassLabel(names=["negative", "positive"])
    full_train = Dataset.from_dict({"text": train_x, "label": train_y}).cast_column(
        "label", label_feature
    )
    test_ds = Dataset.from_dict({"text": test_x, "label": test_y}).cast_column(
        "label", label_feature
    )

    split = full_train.train_test_split(
        test_size=VAL_FRACTION,
        seed=SEED,
        stratify_by_column="label",
    )
    train_ds, val_ds = split["train"], split["test"]

    def tokenize(batch):
        # truncation=True caps at MAX_LEN; padding handled later by the data collator
        # (dynamic padding to longest in batch — faster than padding everything to MAX_LEN).
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])
    return train_ds, val_ds, test_ds


def _compute_metrics(eval_pred) -> dict:
    """Trainer's hook for reporting metrics each epoch."""
    preds = np.argmax(eval_pred.predictions, axis=1)
    labels = eval_pred.label_ids
    return {"accuracy": float((preds == labels).mean())}


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
def train_and_save() -> dict:
    device = get_device()
    print(f"Device: {device}")

    print(f"Loading tokenizer and pretrained model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # num_labels=2 attaches a fresh 2-class classification head on top of
    # DistilBERT's pooled output. Only this head + last few layers really
    # need to move during fine-tuning, but Trainer trains everything.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parameters: {n_params:,}  (trainable: {n_trainable:,})")

    print("Preparing datasets...")
    train_ds, val_ds, test_ds = _build_datasets(tokenizer)
    print(f"  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    # Dynamic padding — pad each batch to its own longest sequence (not global max).
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    total_steps = (len(train_ds) // BATCH_SIZE) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    args = TrainingArguments(
        output_dir=str(MODEL_DIR / "_checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,     # ramp LR from 0 to LR over the first warmup_steps batches
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=50,
        save_total_limit=1,            # keep only the best checkpoint on disk
        report_to="none",              # disable wandb/tensorboard logging
        seed=SEED,
        use_cpu=(device.type == "cpu"),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,    # transformers 5.x: was 'tokenizer=' in 4.x
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    print(f"Fine-tuning for {EPOCHS} epochs (LR={LR}, batch={BATCH_SIZE})...")
    trainer.train()

    # Trainer has already loaded the best-by-val-acc checkpoint into model.
    print("Evaluating best checkpoint on test set (final, reported once)...")
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    test_acc = test_metrics["test_accuracy"]
    print(f"Test accuracy: {test_acc:.4f}")

    print(f"Saving final model + tokenizer → {MODEL_DIR}")
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    return {"test_accuracy": test_acc, "model_path": str(MODEL_DIR)}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
_cached: tuple | None = None


def load_model():
    global _cached
    if _cached is not None:
        return _cached
    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"No fine-tuned model at {MODEL_DIR}. Run: python train.py transformer"
        )
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)
    model.eval()
    _cached = (tokenizer, model, device)
    return _cached


@torch.no_grad()
def predict(text: str) -> tuple[int, float]:
    tokenizer, model, device = load_model()
    # DistilBERT has no segment embeddings, so its forward() rejects
    # token_type_ids. Some tokenizer configs still emit them by default,
    # so disable explicitly here.
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        return_token_type_ids=False,
    ).to(device)
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0]
    label = int(probs.argmax().item())
    return label, float(probs[label].item())
