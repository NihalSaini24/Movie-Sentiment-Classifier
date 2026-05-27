"""Phase 2 — PyTorch LSTM from scratch.

This phase makes explicit what classical ML hid:

  1. Tokenization      — break text into discrete tokens, map to integer IDs.
  2. Embedding         — learn a dense vector per token. Similar words end up
                         near each other in this learned space.
  3. Sequence modeling — an LSTM reads tokens left-to-right, maintaining a
                         hidden state that summarizes "the review so far".
  4. Training loop     — we write forward pass, loss, backward pass, and
                         optimizer step ourselves.

Expected test accuracy: ~85-88%. (Below the TF-IDF baseline! This is normal
without pretrained word vectors — and a useful lesson: bigger models aren't
automatically better.)
"""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .data import load_imdb

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "neural.pt"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
# Vocab is the integer-ID lookup. We cap it at the most-common N words to
# keep the embedding table small; rare words get mapped to <unk>.
VOCAB_SIZE = 25_000
MAX_LEN = 256          # truncate longer reviews; 256 tokens captures plenty of signal
EMBED_DIM = 100        # each word → 100-dimensional vector
HIDDEN_DIM = 128       # size of LSTM's internal memory
NUM_LAYERS = 1         # stacking more layers helps less than you'd hope on this dataset
DROPOUT = 0.5          # random zeroing during training → regularization
BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-3              # Adam's default; a safe starting point for most problems
VAL_FRACTION = 0.1     # hold out 10% of train as validation (model selection)
SEED = 42              # reproducible val split + initialization

# Reserved IDs in the vocabulary.
PAD_ID = 0   # short reviews get padded with <pad> up to batch's longest review
UNK_ID = 1   # words not in vocab map to <unk>


def get_device() -> torch.device:
    """Pick the fastest available backend."""
    if torch.backends.mps.is_available():
        return torch.device("mps")     # Apple Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")    # NVIDIA GPU
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Tokenizer + vocabulary
# ---------------------------------------------------------------------------
# A simple word tokenizer: lowercase, strip HTML <br /> tags (IMDB has those),
# split on non-word characters. Production code might use a subword tokenizer
# (BPE / WordPiece), but word-level is easier to reason about.
_TOKEN_RE = re.compile(r"\b\w+\b")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    text = _BR_RE.sub(" ", text)
    return _TOKEN_RE.findall(text.lower())


class Vocab:
    """Maps tokens ↔ integer IDs. <pad>=0, <unk>=1, then top-N by frequency."""

    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {i: t for t, i in token_to_id.items()}

    @classmethod
    def build(cls, texts: list[str], max_size: int = VOCAB_SIZE) -> "Vocab":
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(tokenize(t))
        # Reserve PAD_ID and UNK_ID, then take the most common (max_size - 2).
        most_common = counter.most_common(max_size - 2)
        token_to_id = {"<pad>": PAD_ID, "<unk>": UNK_ID}
        for word, _ in most_common:
            token_to_id[word] = len(token_to_id)
        return cls(token_to_id)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, max_len: int = MAX_LEN) -> list[int]:
        ids = [self.token_to_id.get(tok, UNK_ID) for tok in tokenize(text)]
        return ids[:max_len]


# ---------------------------------------------------------------------------
# PyTorch Dataset + collate (batching with padding)
# ---------------------------------------------------------------------------
class IMDBDataset(Dataset):
    """Wraps the texts/labels lists in the interface PyTorch's DataLoader expects."""

    def __init__(self, texts: list[str], labels: list[int], vocab: Vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        ids = self.vocab.encode(self.texts[idx])
        return torch.tensor(ids, dtype=torch.long), len(ids), self.labels[idx]


def collate_batch(batch):
    """Pad a batch of variable-length sequences to the longest one in the batch.

    DataLoader calls this on each batch. Without padding, you can't stack
    sequences of different lengths into a single tensor.
    """
    ids_list, lengths, labels = zip(*batch)
    max_len = max(lengths)
    padded = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
    for i, ids in enumerate(ids_list):
        padded[i, : len(ids)] = ids
    return padded, torch.tensor(lengths), torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SentimentLSTM(nn.Module):
    """Embedding → BiLSTM → pooled hidden state → Linear → 2 logits.

    Bidirectional means we run two LSTMs: one left-to-right, one right-to-left,
    and concatenate their final hidden states. This lets the model condition on
    both past AND future context when assigning meaning to each token.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # bidirectional → final hidden has 2 * hidden_dim features
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # ids: (batch, seq_len)  lengths: (batch,)
        emb = self.embedding(ids)                        # → (batch, seq_len, embed_dim)
        out, (h_n, _) = self.lstm(emb)                   # h_n: (2*num_layers, batch, hidden_dim)
        # Take the last layer's forward + backward hidden states and concat them.
        # h_n[-2] is forward direction, h_n[-1] is backward direction.
        last = torch.cat((h_n[-2], h_n[-1]), dim=1)      # → (batch, 2*hidden_dim)
        last = self.dropout(last)
        return self.fc(last)                             # → (batch, num_classes)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for ids, lengths, labels in loader:
        ids, labels = ids.to(device), labels.to(device)
        # The four-line dance every PyTorch training loop performs:
        optimizer.zero_grad()                       # 1. clear gradients from last step
        logits = model(ids, lengths)                # 2. forward pass
        loss = criterion(logits, labels)            # 3. compute loss
        loss.backward()                             # 4a. backward pass: compute gradients
        optimizer.step()                            # 4b. update weights using gradients
        total_loss += loss.item() * ids.size(0)
        n += ids.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Return accuracy over the loader. no_grad turns off gradient tracking — faster."""
    model.eval()
    correct = 0
    total = 0
    for ids, lengths, labels in loader:
        ids, labels = ids.to(device), labels.to(device)
        logits = model(ids, lengths)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def _train_val_split(texts: list[str], labels: list[int], val_frac: float, seed: int):
    """Carve a stratified val split out of the train set.

    "Stratified" = keep the positive/negative ratio the same in train and val.
    IMDB ships already balanced 50/50; a stratified split keeps it that way.
    """
    rng = random.Random(seed)
    idx_pos = [i for i, y in enumerate(labels) if y == 1]
    idx_neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    n_val_pos = int(len(idx_pos) * val_frac)
    n_val_neg = int(len(idx_neg) * val_frac)
    val_idx = set(idx_pos[:n_val_pos] + idx_neg[:n_val_neg])
    train_x, train_y, val_x, val_y = [], [], [], []
    for i, (t, y) in enumerate(zip(texts, labels)):
        if i in val_idx:
            val_x.append(t); val_y.append(y)
        else:
            train_x.append(t); train_y.append(y)
    return train_x, train_y, val_x, val_y


def train_and_save() -> dict:
    torch.manual_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    print("Loading IMDB dataset...")
    full_train_x, full_train_y, test_x, test_y = load_imdb()

    print(f"Splitting train into train/val ({1-VAL_FRACTION:.0%}/{VAL_FRACTION:.0%}, stratified)...")
    train_x, train_y, val_x, val_y = _train_val_split(
        full_train_x, full_train_y, VAL_FRACTION, SEED
    )
    print(f"  train: {len(train_x)}  val: {len(val_x)}  test: {len(test_x)}")

    print("Building vocabulary from training texts only...")
    # Build vocab from train ONLY — don't peek at val/test.
    vocab = Vocab.build(train_x)
    print(f"  vocab size: {len(vocab)}")

    train_ds = IMDBDataset(train_x, train_y, vocab)
    val_ds = IMDBDataset(val_x, val_y, vocab)
    test_ds = IMDBDataset(test_x, test_y, vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = SentimentLSTM(vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training for {EPOCHS} epochs (saving checkpoint when val improves)...")
    best_val = 0.0
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = evaluate(model, val_loader, device)
        improved = val_acc > best_val
        marker = " ★ (saved)" if improved else ""
        print(f"  epoch {epoch}/{EPOCHS}  loss={train_loss:.4f}  val_acc={val_acc:.4f}{marker}")
        if improved:
            best_val = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab.token_to_id,
                    "hparams": {
                        "vocab_size": len(vocab),
                        "embed_dim": EMBED_DIM,
                        "hidden_dim": HIDDEN_DIM,
                        "num_layers": NUM_LAYERS,
                        "dropout": DROPOUT,
                    },
                },
                MODEL_PATH,
            )

    # Reload the best checkpoint and report a single, honest test accuracy.
    print(f"\nReloading best checkpoint (epoch {best_epoch}, val={best_val:.4f})...")
    global _cached_model
    _cached_model = None  # invalidate cache so load_model() rereads
    _, model, _ = load_model()
    test_acc = evaluate(model, test_loader, device)
    print(f"Test accuracy of best checkpoint: {test_acc:.4f}")
    print(f"Saved model → {MODEL_PATH}")
    return {"val_accuracy": best_val, "test_accuracy": test_acc, "model_path": str(MODEL_PATH)}


_cached_model: tuple[Vocab, SentimentLSTM, torch.device] | None = None


def load_model() -> tuple[Vocab, SentimentLSTM, torch.device]:
    """Cached load — the Streamlit app calls predict() many times per session."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run: python train.py neural"
        )
    device = get_device()
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    vocab = Vocab(ckpt["vocab"])
    hp = ckpt["hparams"]
    model = SentimentLSTM(
        vocab_size=hp["vocab_size"],
        embed_dim=hp["embed_dim"],
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _cached_model = (vocab, model, device)
    return _cached_model


@torch.no_grad()
def predict(text: str) -> tuple[int, float]:
    vocab, model, device = load_model()
    ids = vocab.encode(text)
    if not ids:
        ids = [UNK_ID]
    ids_t = torch.tensor([ids], dtype=torch.long).to(device)
    lengths = torch.tensor([len(ids)])
    logits = model(ids_t, lengths)
    probs = torch.softmax(logits, dim=1)[0]
    label = int(probs.argmax().item())
    return label, float(probs[label].item())
