"""
Feedforward Neural Network for political bias classification.
Uses TF-IDF features fed into a PyTorch MLP.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path("../data/processed")
RESULTS_DIR = Path("../results")
LABELS = ["left", "center", "right"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BiasClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df["clean_text"].fillna("").values, df["label"].values


def plot_training_curve(train_losses: list, val_losses: list, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train loss")
    ax.plot(val_losses, label="Val loss")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="FNN Training Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved training curve -> {save_path}")


def plot_confusion_matrix(cm: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(LABELS)),
        yticks=range(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix -> {save_path}")


def to_tensor_dataset(X_sparse, y_enc: np.ndarray) -> TensorDataset:
    X_dense = torch.tensor(X_sparse.toarray(), dtype=torch.float32)
    y_tensor = torch.tensor(y_enc, dtype=torch.long)
    return TensorDataset(X_dense, y_tensor)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-3,
) -> tuple[list, list]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(y_batch)
        train_losses.append(epoch_loss / len(train_loader.dataset))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                val_loss += criterion(model(X_batch), y_batch).item() * len(y_batch)
        val_losses.append(val_loss / len(val_loader.dataset))

        if epoch % 5 == 0:
            print(f"  Epoch {epoch:>3}/{epochs}  train_loss={train_losses[-1]:.4f}  val_loss={val_losses[-1]:.4f}")

    return train_losses, val_losses


def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X_batch, _ in loader:
            logits = model(X_batch.to(DEVICE))
            preds.extend(logits.argmax(dim=1).cpu().numpy())
    return np.array(preds)


def main(
    max_features: int = 50_000,
    hidden_dim: int = 256,
    dropout: float = 0.3,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {DEVICE}")

    print("Loading data...")
    X_train_raw, y_train_raw = load_split("train")
    X_val_raw, y_val_raw = load_split("val")
    X_test_raw, y_test_raw = load_split("test")

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=max_features, min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train_raw)
    X_val = vectorizer.transform(X_val_raw)
    X_test = vectorizer.transform(X_test_raw)

    le = LabelEncoder()
    le.fit(LABELS)
    y_train = le.transform(y_train_raw)
    y_val = le.transform(y_val_raw)
    y_test = le.transform(y_test_raw)

    train_ds = to_tensor_dataset(X_train, y_train)
    val_ds = to_tensor_dataset(X_val, y_val)
    test_ds = to_tensor_dataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    model = BiasClassifier(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(LABELS),
        dropout=dropout,
    ).to(DEVICE)

    print(f"\nTraining FNN  (epochs={epochs}, lr={lr}, hidden={hidden_dim}, dropout={dropout})")
    train_losses, val_losses = train(model, train_loader, val_loader, epochs=epochs, lr=lr)
    plot_training_curve(train_losses, val_losses, RESULTS_DIR / "fnn_training_curve.png")

    print("\n--- Evaluation ---")
    for split_name, loader, y_true_enc in [
        ("Val", val_loader, y_val),
        ("Test", test_loader, y_test),
    ]:
        y_pred_enc = predict(model, loader)
        y_true_str = le.inverse_transform(y_true_enc)
        y_pred_str = le.inverse_transform(y_pred_enc)

        acc = accuracy_score(y_true_str, y_pred_str)
        macro_f1 = f1_score(y_true_str, y_pred_str, average="macro", labels=LABELS, zero_division=0)
        print(f"\n[{split_name}]  Accuracy: {acc:.4f}  |  Macro F1: {macro_f1:.4f}")
        print(classification_report(y_true_str, y_pred_str, labels=LABELS, zero_division=0))

        cm = confusion_matrix(y_true_str, y_pred_str, labels=LABELS)
        plot_confusion_matrix(
            cm,
            title=f"FNN — {split_name} confusion matrix",
            save_path=RESULTS_DIR / f"cm_fnn_{split_name.lower()}.png",
        )

    torch.save(model.state_dict(), RESULTS_DIR / "fnn_model.pt")
    print(f"\nSaved model weights -> {RESULTS_DIR / 'fnn_model.pt'}")


if __name__ == "__main__":
    main()
