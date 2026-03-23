"""
Baseline models: TF-IDF + Logistic Regression and Multinomial Naive Bayes.
Trains on train.csv, tunes on val.csv, reports final metrics on test.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).parent.parent / "results"
LABELS = ["left", "center", "right"]


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df["clean_text"].fillna("").values, df["label"].values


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
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix -> {save_path}")


def evaluate(model, X_val, y_val, X_test, y_test, name: str) -> dict:
    """Evaluate on val then test; print full report; save confusion matrix."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    for split_name, X, y in [("Val", X_val, y_val), ("Test", X_test, y_test)]:
        y_pred = model.predict(X)
        acc = accuracy_score(y, y_pred)
        macro_f1 = f1_score(y, y_pred, average="macro", labels=LABELS, zero_division=0)
        print(f"\n[{split_name}]  Accuracy: {acc:.4f}  |  Macro F1: {macro_f1:.4f}")
        print(classification_report(y, y_pred, labels=LABELS, zero_division=0))

        cm = confusion_matrix(y, y_pred, labels=LABELS)
        tag = name.lower().replace(" ", "_")
        plot_confusion_matrix(
            cm,
            title=f"{name} — {split_name} confusion matrix",
            save_path=RESULTS_DIR / f"cm_{tag}_{split_name.lower()}.png",
        )

    y_test_pred = model.predict(X_test)
    return {
        "model": name,
        "test_accuracy": accuracy_score(y_test, y_test_pred),
        "test_macro_f1": f1_score(
            y_test, y_test_pred, average="macro", labels=LABELS, zero_division=0
        ),
    }


def build_logreg(C: float = 1.0, ngram_max: int = 1, max_features: int = 50_000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            solver="lbfgs",
            C=C,
            penalty="l2",
            max_iter=1000,
            random_state=42,
        )),
    ])


def build_nb(alpha: float = 1.0, ngram_max: int = 1, max_features: int = 50_000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=2,
            sublinear_tf=False,  # NB expects raw-ish counts; sublinear_tf not ideal
        )),
        ("clf", MultinomialNB(alpha=alpha)),
    ])


def tune_logreg(X_train, y_train, X_val, y_val) -> Pipeline:
    """Grid search over C and ngram_range on the validation set."""
    best_f1, best_model, best_cfg = -1.0, None, {}

    for C in [0.1, 1.0, 10.0]:
        for ngram_max in [1, 2]:
            model = build_logreg(C=C, ngram_max=ngram_max)
            model.fit(X_train, y_train)
            f1 = f1_score(
                y_val, model.predict(X_val),
                average="macro", labels=LABELS, zero_division=0,
            )
            print(f"  LR  C={C:<5} ngram=(1,{ngram_max})  val macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_model, best_cfg = f1, model, {"C": C, "ngram_max": ngram_max}

    print(f"  -> Best LR config: {best_cfg}  (val macro-F1={best_f1:.4f})")
    return best_model


def tune_nb(X_train, y_train, X_val, y_val) -> Pipeline:
    """Grid search over alpha on the validation set."""
    best_f1, best_model, best_cfg = -1.0, None, {}

    for alpha in [0.01, 0.1, 0.5, 1.0]:
        for ngram_max in [1, 2]:
            model = build_nb(alpha=alpha, ngram_max=ngram_max)
            model.fit(X_train, y_train)
            f1 = f1_score(
                y_val, model.predict(X_val),
                average="macro", labels=LABELS, zero_division=0,
            )
            print(f"  NB  alpha={alpha:<5} ngram=(1,{ngram_max})  val macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_model, best_cfg = f1, model, {"alpha": alpha, "ngram_max": ngram_max}

    print(f"  -> Best NB config: {best_cfg}  (val macro-F1={best_f1:.4f})")
    return best_model


def main() -> None:
    print("Loading data...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    results = []

    print("\n--- Tuning Logistic Regression ---")
    lr_model = tune_logreg(X_train, y_train, X_val, y_val)
    results.append(evaluate(lr_model, X_val, y_val, X_test, y_test, "Logistic Regression"))

    print("\n--- Tuning Naive Bayes ---")
    nb_model = tune_nb(X_train, y_train, X_val, y_val)
    results.append(evaluate(nb_model, X_val, y_val, X_test, y_test, "Naive Bayes"))

    print("\n--- Summary ---")
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / "baseline_summary.csv", index=False)
    print(f"\nSaved summary -> {RESULTS_DIR / 'baseline_summary.csv'}")


if __name__ == "__main__":
    main()
