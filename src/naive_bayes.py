"""
Naive Bayes classifier for political bias classification.

Implements:
  - MultinomialNB with TF-IDF (primary NB model)
  - ComplementNB with TF-IDF (often better for imbalanced classes)
  - K-fold cross-validation for robust hyperparameter tuning
  - Top features per class analysis (most predictive words)
  - Confusion matrix and classification report on test set

Usage:
  python3 naive_bayes.py or python naive_bayes.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

DATA_DIR = Path("../data/processed")
RESULTS_DIR = Path("../results")
LABELS = ["left", "center", "right"]
N_FOLDS = 5  # for k-fold cross-validation



def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df["clean_text"].fillna("").values, df["label"].values



def build_multinomial_nb(alpha: float = 1.0, ngram_max: int = 1, max_features: int = 50_000) -> Pipeline:
    """MultinomialNB pipeline. Uses raw TF-IDF weights (no sublinear_tf) since
    MultinomialNB expects non-negative, count-like features."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=2,
            sublinear_tf=False,
        )),
        ("clf", MultinomialNB(alpha=alpha)),
    ])


def build_complement_nb(alpha: float = 1.0, ngram_max: int = 1, max_features: int = 50_000) -> Pipeline:
    """ComplementNB pipeline. Trained on the *complement* of each class,
    which corrects for the class imbalance in this dataset (left ~47%)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=2,
            sublinear_tf=False,
        )),
        ("clf", ComplementNB(alpha=alpha)),
    ])


def tune_with_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "multinomial",
) -> Pipeline:
    """
    Grid search over alpha and ngram_range using stratified k-fold CV.
    More robust than tuning on a single val split.
    """
    builder = build_multinomial_nb if model_type == "multinomial" else build_complement_nb
    label = "MultinomialNB" if model_type == "multinomial" else "ComplementNB"

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    best_score, best_model, best_cfg = -1.0, None, {}

    print(f"\n--- Tuning {label} with {N_FOLDS}-fold CV ---")
    for alpha in [0.01, 0.1, 0.5, 1.0]:
        for ngram_max in [1, 2]:
            model = builder(alpha=alpha, ngram_max=ngram_max)
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=kf,
                scoring="f1_macro",
                n_jobs=-1,
            )
            mean_f1 = cv_scores.mean()
            std_f1 = cv_scores.std()
            print(f"  alpha={alpha:<5} ngram=(1,{ngram_max})  CV macro-F1={mean_f1:.4f} ± {std_f1:.4f}")

            if mean_f1 > best_score:
                best_score = mean_f1
                best_cfg = {"alpha": alpha, "ngram_max": ngram_max}
                # refit on full training set with best config
                best_model = builder(alpha=alpha, ngram_max=ngram_max)

    print(f"  -> Best {label} config: {best_cfg}  (CV macro-F1={best_score:.4f})")
    best_model.fit(X_train, y_train)
    return best_model


def print_top_features(model: Pipeline, n: int = 15) -> None:
    """
    Print the most predictive words for each class using the NB log-probabilities.
    Works for both MultinomialNB and ComplementNB.
    """
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())

    print(f"\n--- Top {n} features per class ---")
    for i, label in enumerate(clf.classes_):
        # log_prob or feature_log_prob_ gives per-class word weights
        top_indices = np.argsort(clf.feature_log_prob_[i])[-n:][::-1]
        top_words = feature_names[top_indices]
        print(f"\n  [{label.upper()}]")
        print("  " + ",  ".join(top_words))


def plot_top_features(model: Pipeline, n: int = 15, save_path: Path = None) -> None:
    """Bar chart of top N features per class side by side."""
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())

    fig, axes = plt.subplots(1, len(clf.classes_), figsize=(16, 6), sharey=False)
    colors = {"left": "#3b82f6", "center": "#8b5cf6", "right": "#ef4444"}

    for ax, (i, label) in zip(axes, enumerate(clf.classes_)):
        top_indices = np.argsort(clf.feature_log_prob_[i])[-n:]
        top_words = feature_names[top_indices]
        top_scores = clf.feature_log_prob_[i][top_indices]

        ax.barh(top_words, top_scores, color=colors.get(label, "gray"))
        ax.set_title(f"{label.upper()}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Log probability")
        ax.tick_params(axis="y", labelsize=9)

    fig.suptitle("Top Predictive Features per Class (Naive Bayes)", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved top features plot -> {save_path}")
    plt.close(fig)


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


def evaluate(model: Pipeline, X_val, y_val, X_test, y_test, name: str) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {name} — Final Evaluation")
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



def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    results = []

    # --- MultinomialNB ---
    mnb_model = tune_with_cv(X_train, y_train, model_type="multinomial")
    results.append(evaluate(mnb_model, X_val, y_val, X_test, y_test, "Multinomial NB"))
    print_top_features(mnb_model)
    plot_top_features(
        mnb_model,
        save_path=RESULTS_DIR / "nb_top_features_multinomial.png",
    )

    # --- ComplementNB ---
    cnb_model = tune_with_cv(X_train, y_train, model_type="complement")
    results.append(evaluate(cnb_model, X_val, y_val, X_test, y_test, "Complement NB"))
    print_top_features(cnb_model)
    plot_top_features(
        cnb_model,
        save_path=RESULTS_DIR / "nb_top_features_complement.png",
    )

    # --- Summary ---
    print("\n--- Summary ---")
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / "nb_summary.csv", index=False)
    print(f"\nSaved summary -> {RESULTS_DIR / 'nb_summary.csv'}")


if __name__ == "__main__":
    main()