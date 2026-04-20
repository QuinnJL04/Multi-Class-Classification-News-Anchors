# Vijay, Quinn, Paolo Transformer w/ FFN model
# much of this is based off notebooks 9, 10, and 11

import argparse
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR
import spacy

config_map = {
    # Data
    "data_dir": "../data/processed",
    "max_seq_len": 256,  # max tokens per article (truncate/pad to this)
    "vocab_size": 20_000,  # vocabulary size (top-k words kept)
    "min_freq": 2,  # minimum word frequency to include in vocab
    # Model architecture
    "embed_dim": 128,  # token embedding dimension
    "n_heads": 8,  # number of attention heads (embed_dim must be divisible)
    "n_layers": 2,  # number of transformer encoder layers
    "ff_dim": 256,  # feed-forward hidden dim inside transformer
    "dropout": 0.4,
    # Classification head
    "classification_hidden_dim": 128,  # hidden dim of the final MLP classifier head
    # Training
    "batch_size": 32,
    "num_epochs": 2_000,
    "learning_rate": 1e-4,
    "weight_decay": 1e-3,
    "grad_clip": 1.0,
    "seed": 1338,
    "early_stopping": True,
    "early_stopping_patience": 150,
    # I/O
    "verbose": False,
    "checkpoint_path": "../results/ffn/best_model.pt",
    "log_every": 50,  # print training loss every N batches
    "plot_path": "../results/ffn/training_curves.png",
}

LABEL_MAP = {"left": 0, "center": 1, "right": 2}
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class Vocab:
    PAD, UNK, CLS, SEP = "<pad>", "<unk>", "<cls>", "<sep>"

    def __init__(self, max_size: int, min_freq: int):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx: dict = {}
        self.idx2word: list = []
        # pay the cost of loading the language model just once at startup
        self.nlp = spacy.load("en_core_web_sm")

    def tokenize(self, text: str):
        return [token.text.lower() for token in self.nlp(text)]

    def build(self, texts: list[str], verbose: bool):
        from collections import Counter

        counter = Counter()
        for text in texts:
            counter.update(text.lower().split())

        # Special tokens first
        specials = [self.PAD, self.UNK, self.CLS, self.SEP]
        vocab_words = specials + [
            w
            for w, c in counter.most_common()
            if c >= self.min_freq and w not in specials
        ]
        if len(vocab_words) > self.max_size and verbose:
            print(
                f"length of vocab words {len(vocab_words)} exceeds max size {self.max_size}"
            )
        vocab_words = vocab_words[: self.max_size]

        self.idx2word = vocab_words
        self.word2idx = {w: i for i, w in enumerate(vocab_words)}
        if verbose:
            print(f"Vocabulary size: {len(self.idx2word)}")

    def encode(self, title_text: str, article_text: str, max_len: int) -> list[int]:
        unk_id = self.word2idx[self.UNK]
        cls_id = self.word2idx[self.CLS]
        pad_id = self.word2idx[self.PAD]
        sep_id = self.word2idx[self.SEP]

        title_tokens = [self.word2idx.get(w, unk_id) for w in self.tokenize(title_text)]

        article_tokens = [
            self.word2idx.get(w, unk_id) for w in self.tokenize(article_text)
        ]

        tokens = [cls_id] + title_tokens + [sep_id] + article_tokens
        tokens = tokens[:max_len]
        tokens += [pad_id] * (max_len - len(tokens))
        return tokens

    def __len__(self):
        return len(self.idx2word)

    def save(self, path: str):
        torch.save({"idx2word": self.idx2word, "word2idx": self.word2idx}, path)

    @staticmethod
    def load(path: str):
        v = Vocab(0, 0)
        data = torch.load(path, weights_only=False)
        v.idx2word = data["idx2word"]
        v.word2idx = data["word2idx"]
        return v


class NewsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_len: int):
        titles = df["title"].fillna("").tolist()
        article_text = df["clean_text"].fillna("").tolist()

        encoded = [
            vocab.encode(title, article, max_len)
            for title, article in zip(titles, article_text)
        ]

        self.encodings = torch.tensor(encoded, dtype=torch.long)
        self.labels = torch.tensor(
            [
                torch.tensor(LABEL_MAP[str(label).lower()], dtype=torch.long)
                for label in df["label"].tolist()
            ],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.encodings[idx], self.labels[idx]


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, embed_dim)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class NewsClassifier(nn.Module):
    def __init__(self, config_options: dict, vocab_size: int):
        super().__init__()
        E = config_options["embed_dim"]
        H = config_options["n_heads"]
        L = config_options["n_layers"]
        FF = config_options["ff_dim"]
        DR = config_options["dropout"]
        CL = config_options["classification_hidden_dim"]
        SEQ = config_options["max_seq_len"]
        num_classes = len(LABEL_MAP)

        self.embedding = nn.Embedding(vocab_size, E, padding_idx=0)
        self.pos_enc = PositionalEncoding(E, SEQ, DR)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=E,
            nhead=H,
            dim_feedforward=FF,
            dropout=DR,
            batch_first=True,  # norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=L)

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(E),
            nn.Linear(E, CL),
            nn.GELU(),
            nn.Dropout(DR),
            nn.Linear(CL, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T)  long tensor of token ids
        # True where padding
        pad_mask = x == 0
        # (B, T, E)
        emb = self.embedding(x)
        emb = self.pos_enc(emb)
        # (B, T, E)
        enc = self.transformer(emb, src_key_padding_mask=pad_mask)
        # CLS token (first position)
        cls_repr = enc[:, 0, :]
        # (B, num_classes)
        logits = self.classifier(cls_repr)
        return logits


def plot_curves(history: dict, config_options: dict):
    path = config_options["plot_path"]

    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    fig.suptitle(
        f"Training Curves for {epochs[-1]} epochs", fontsize=14, fontweight="bold"
    )

    ax1.plot(
        epochs,
        history["train_loss"],
        "o-",
        label="Train loss",
        color="r",
        linewidth=2,
        markersize=5,
    )
    ax1.plot(
        epochs,
        history["val_loss"],
        "s--",
        label="Val loss",
        color="b",
        linewidth=2,
        markersize=5,
    )

    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(
        epochs,
        history["train_acc"],
        "o-",
        label="Train acc",
        color="r",
        linewidth=2,
        markersize=5,
    )
    ax2.plot(
        epochs,
        history["val_acc"],
        "s--",
        label="Val acc",
        color="b",
        linewidth=2,
        markersize=5,
    )
    ax2.set_ylabel("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {path}")


def train_epoch(model, loader, optimizer, scheduler, device, config_options):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config_options["grad_clip"])
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += y.size(0)

        if (step + 1) % config_options["log_every"] == 0 and config_options["verbose"]:
            print(f"[step {step + 1}] training loss={round(loss.item(), 4)}")

    scheduler.step()
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def load_data(config_options):
    base = config_options["data_dir"]
    train_df = pd.read_csv(os.path.join(base, "train.csv"))
    val_df = pd.read_csv(os.path.join(base, "val.csv"))
    test_df = pd.read_csv(os.path.join(base, "test.csv"))
    return train_df, val_df, test_df


def run_train(config_options):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config_options["verbose"]:
        print(f"Device: {device}")

    train_df, val_df, _ = load_data(config_options)

    # Build vocabulary
    vocab = Vocab(
        max_size=config_options["vocab_size"], min_freq=config_options["min_freq"]
    )
    vocab.build(train_df["clean_text"].fillna("").tolist(), config_options["verbose"])
    vocab.save("../results/ffn/vocab.pt")

    train_ds = NewsDataset(train_df, vocab, config_options["max_seq_len"])
    val_ds = NewsDataset(val_df, vocab, config_options["max_seq_len"])

    train_loader = DataLoader(
        train_ds, batch_size=config_options["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config_options["batch_size"], shuffle=False
    )

    model = NewsClassifier(config_options, vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if config_options["verbose"]:
        print(f"Trainable parameters: {n_params:,}")

    optimizer = AdamW(
        model.parameters(),
        lr=config_options["learning_rate"],
        weight_decay=config_options["weight_decay"],
    )
    scheduler = ExponentialLR(optimizer, gamma=0.99)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_since_improvement = 0

    if config_options["verbose"]:
        print(
            f"Beginning model training. Training for {config_options['num_epochs']} epochs"
        )

    for epoch in range(1, config_options["num_epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, config_options
        )
        vl_loss, vl_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        if config_options["verbose"]:
            print(
                f"Epoch {epoch}/{config_options['num_epochs']} | "
                f"train loss={round(tr_loss, 4)} acc={round(tr_acc, 4)} | "
                f"val loss={round(vl_loss, 4)} acc={round(vl_acc, 4)} | {round(elapsed, 1)}s"
            )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), config_options["checkpoint_path"])

            if config_options["verbose"]:
                print(f"Saved best model (val acc={round(best_val_acc, 4)})")

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            if config_options["verbose"]:
                print(
                    "Patience reset: Current val loss is better than previous best val loss"
                )

            epochs_since_improvement = 0

        if config_options["early_stopping"]:
            if epochs_since_improvement >= config_options["early_stopping_patience"]:
                if config_options["verbose"]:
                    print(f"Early stopping after {epoch} epochs")
                break

            epochs_since_improvement += 1

    if config_options["verbose"]:
        print(f"\nBest validation accuracy: {round(best_val_acc, 4)}")

    plot_curves(history, config_options)


def run_eval(config_options):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocab.load("../results/ffn/vocab.pt")
    _, _, test_df = load_data(config_options)
    test_ds = NewsDataset(test_df, vocab, config_options["max_seq_len"])
    test_loader = DataLoader(
        test_ds, batch_size=config_options["batch_size"], shuffle=False
    )

    model = NewsClassifier(config_options, vocab_size=len(vocab)).to(device)
    model.load_state_dict(
        torch.load(
            config_options["checkpoint_path"], map_location=device, weights_only=True
        )
    )

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"Test  loss={round(test_loss, 4)}  acc={round(test_acc, 4)}")

    # Per-class accuracy
    model.eval()
    per_class = {
        k: {"tp": 0, "fp": 0, "fn": 0, "correct": 0, "total": 0} for k in LABEL_MAP
    }
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=-1)
            for pred, true in zip(preds.cpu().tolist(), y.cpu().tolist()):
                true_label = IDX_TO_LABEL[true]
                pred_label = IDX_TO_LABEL[pred]

                per_class[true_label]["total"] += 1
                per_class[true_label]["correct"] += int(pred == true)

                if pred == true:
                    per_class[true_label]["tp"] += 1
                else:
                    per_class[true_label]["fn"] += 1
                    per_class[pred_label]["fp"] += 1

    print("\nPer-class accuracy:")
    for label, counts in per_class.items():
        acc = counts["correct"] / max(counts["total"], 1)
        print(f"{label}: {round(acc, 4)}  ({counts['correct']}/{counts['total']})")

    f1_scores = []
    for label, c in per_class.items():
        acc = c["correct"] / max(c["total"], 1)
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rec = c["tp"] / max(c["tp"] + c["fn"], 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores)
    print(f"\n  Macro F1: {round(macro_f1, 4)}")


def run_predict(config_options, text: str, title: str):
    device = torch.device("cpu")
    vocab = Vocab.load("../results/ffn/vocab.pt")
    model = NewsClassifier(config_options, vocab_size=len(vocab)).to(device)
    model.load_state_dict(
        torch.load(
            config_options["checkpoint_path"], map_location=device, weights_only=True
        )
    )
    model.eval()

    # DEBUG: below
    if config_options["verbose"]:
        print(f"User entered text has crude length of {len(text.split())}")

    tokens = torch.tensor(
        vocab.encode(title, text, config_options["max_seq_len"]), dtype=torch.long
    ).unsqueeze(0)

    # DEBUG: below
    if config_options["verbose"]:
        print(f"User entered text has vocab length of {len(tokens)} ")

    print("REMOVE THE DEBUG STATEMENTS LATER")
    breakpoint()

    with torch.no_grad():
        logits = model(tokens)
        probs = torch.nn.functional.softmax(logits, dim=-1).squeeze()

    print("\nPrediction:")
    for label, idx in sorted(LABEL_MAP.items(), key=lambda x: x[1]):
        bar = "█" * int(probs[idx].item() * 40)
        print(f"{label:8s} {round(probs[idx].item(), 4)}  {bar}")
    pred = IDX_TO_LABEL[probs.argmax().item()]
    print(f"\nPredicted class: {pred.upper()}")


def main():
    parser = argparse.ArgumentParser(description="News bias classifier")
    parser.add_argument("--mode", choices=["train", "eval", "predict"], required=True)
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Title for the made up article text to be used with --mode predict",
    )
    parser.add_argument(
        "--text", type=str, default="", help="Article text for --mode predict"
    )
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--verbose", "--v", action="store_true", default=False)
    args = parser.parse_args()

    config_options = config_map.copy()

    verbose = args.verbose
    config_options["verbose"] = verbose

    if args.data_dir:
        config_options["data_dir"] = args.data_dir

    set_seed(config_options["seed"])

    if args.mode == "train":
        run_train(config_options)
    elif args.mode == "eval":
        run_eval(config_options)
    elif args.mode == "predict":
        if not args.text:
            parser.error("--mode predict requires --text")
        if not os.path.exists(config_options["checkpoint_path"]) or not os.path.exists(
            "../results/ffn/vocab.pt"
        ):
            parser.error("No trained model found. Run --mode train first.")
        run_predict(config_options, args.text, args.title)


if __name__ == "__main__":
    main()
