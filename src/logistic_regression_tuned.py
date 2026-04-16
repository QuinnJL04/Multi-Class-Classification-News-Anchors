import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")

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
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "lr_tuned"
LABELS = ["left", "center", "right"]


def load_split(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (clean_text, title, labels)."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    texts = df["clean_text"].fillna("").values
    titles = df["title"].fillna("").values
    labels = df["label"].values
    return texts, titles, labels


def combine_title_text(texts: np.ndarray, titles: np.ndarray) -> np.ndarray:
    """Prepend title to body — title is short but highly informative for bias."""
    return np.array([f"{t} {b}" for t, b in zip(titles, texts)])

def make_lr(C: float, class_weight, use_l1: bool = False) -> LogisticRegression:
    if use_l1:
        # saga is required for L1 in multi-class
        return LogisticRegression(
            solver="saga", C=C, l1_ratio=1.0,
            class_weight=class_weight, max_iter=2000, random_state=42,
        )
    else:
        # lbfgs is the fastest solver for L2 multi-class
        return LogisticRegression(
            solver="lbfgs", C=C,
            class_weight=class_weight, max_iter=1000, random_state=42,
        )


def build_word_pipeline(C, ngram_max, max_features, class_weight,
                        use_l1=False, min_df=2) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("clf", make_lr(C, class_weight, use_l1)),
    ])


def build_word_char_pipeline(C, word_ngram_max, max_features_word,
                              max_features_char, class_weight,
                              use_l1=False, min_df=2) -> Pipeline:
    """Word TF-IDF + char-wb TF-IDF via FeatureUnion."""
    char_ngram_max = min(word_ngram_max + 2, 6)
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, word_ngram_max),
            max_features=max_features_word,
            min_df=min_df,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, char_ngram_max),
            max_features=max_features_char,
            min_df=min_df,
            sublinear_tf=True,
        )),
    ])
    # Use saga when char features are included (sparse concat, l2 still fine)
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(
            solver="saga", C=C,
            l1_ratio=1.0 if use_l1 else 0.0,
            class_weight=class_weight,
            max_iter=1000, random_state=42,
        )),
    ])

def plot_confusion_matrix(cm: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(LABELS)), yticks=range(len(LABELS)),
        xticklabels=LABELS, yticklabels=LABELS,
        xlabel="Predicted", ylabel="True", title=title,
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


def evaluate_model(model, X_val, y_val, X_test, y_test, label: str) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*65}")
    print(f"  FINAL: {label}")
    print(f"{'='*65}")
    rows = {}
    for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        y_pred = model.predict(X)
        acc = accuracy_score(y, y_pred)
        mf1 = f1_score(y, y_pred, average="macro", labels=LABELS, zero_division=0)
        print(f"\n[{split_name.upper()}]  Accuracy: {acc:.4f}  |  Macro F1: {mf1:.4f}")
        print(classification_report(y, y_pred, labels=LABELS, zero_division=0))
        cm = confusion_matrix(y, y_pred, labels=LABELS)
        tag = label.lower().replace(" ", "_")
        plot_confusion_matrix(cm, f"{label} — {split_name}",
                              RESULTS_DIR / f"cm_{tag}_{split_name}.png")
        rows[split_name] = {"accuracy": acc, "macro_f1": mf1}
    return {
        "model": label,
        "val_accuracy":   rows["val"]["accuracy"],
        "val_macro_f1":   rows["val"]["macro_f1"],
        "test_accuracy":  rows["test"]["accuracy"],
        "test_macro_f1":  rows["test"]["macro_f1"],
    }


def stage1_feature_ablation(
    X_train_text, X_train_combined, y_train,
    X_val_text,   X_val_combined,   y_val,
):
    """
    At a fixed mid-range C, compare:
      - text-only vs title+text
      - word-only vs word+char
    Returns best (use_title, use_char).
    """
    print("\n" + "="*65)
    print("STAGE 1 – Feature Ablation  (C=5.0, ngram=2, balanced)")
    print("="*65)

    configs = [
        ("text  + word only",      False, False),
        ("title + word only",      True,  False),
        ("text  + word+char",      False, True),
        ("title + word+char",      True,  True),
    ]

    best_f1, best_cfg = -1.0, None
    for desc, use_title, use_char in configs:
        X_tr = X_train_combined if use_title else X_train_text
        X_v  = X_val_combined   if use_title else X_val_text

        if use_char:
            model = build_word_char_pipeline(
                C=5.0, word_ngram_max=2,
                max_features_word=100_000, max_features_char=50_000,
                class_weight="balanced",
            )
        else:
            model = build_word_pipeline(
                C=5.0, ngram_max=2, max_features=150_000,
                class_weight="balanced",
            )

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_v)
        acc = accuracy_score(y_val, y_pred)
        f1  = f1_score(y_val, y_pred, average="macro", labels=LABELS, zero_division=0)
        print(f"  [{desc:<26}]  val acc={acc:.4f}  macro-F1={f1:.4f}")

        if f1 > best_f1:
            best_f1, best_cfg = f1, (use_title, use_char)

    use_title, use_char = best_cfg
    print(f"\n  -> Best: use_title={use_title}, use_char={use_char}  (val macro-F1={best_f1:.4f})")
    return use_title, use_char


def stage2_sweep(X_train, y_train, X_val, y_val, use_char: bool):
    print("\n" + "="*65)
    print("STAGE 2 – Hyperparameter Sweep")
    print("="*65)

    # Most impactful axes; max_features fixed at 150k (sweet spot from ablation)
    C_values      = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    ngram_maxes   = [1, 2, 3]
    class_weights = [None, "balanced"]
    # L2 only here (much faster); L1 tried in Stage 3
    MAX_FEATURES  = 150_000

    total = len(C_values) * len(ngram_maxes) * len(class_weights)
    done  = 0
    best_f1, best_model, best_cfg = -1.0, None, {}

    for cw in class_weights:
        for ng in ngram_maxes:
            for C in C_values:
                if use_char:
                    model = build_word_char_pipeline(
                        C=C, word_ngram_max=ng,
                        max_features_word=MAX_FEATURES,
                        max_features_char=MAX_FEATURES // 3,
                        class_weight=cw,
                    )
                else:
                    model = build_word_pipeline(
                        C=C, ngram_max=ng, max_features=MAX_FEATURES,
                        class_weight=cw,
                    )

                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                f1  = f1_score(y_val, y_pred, average="macro", labels=LABELS, zero_division=0)
                acc = accuracy_score(y_val, y_pred)
                done += 1

                cfg = {"C": C, "ngram_max": ng, "class_weight": cw,
                       "max_features": MAX_FEATURES, "l1_ratio": 0.0}
                print(f"  [{done:>2}/{total}] C={C:<5} ng={ng} "
                      f"cw={str(cw):<10}  val acc={acc:.4f}  macro-F1={f1:.4f}")

                if f1 > best_f1:
                    best_f1, best_model, best_cfg = f1, model, cfg

    print(f"\n  -> Best L2 config: {best_cfg}  (val macro-F1={best_f1:.4f})")
    return best_model, best_cfg, best_f1

def stage3_l1_check(X_train, y_train, X_val, y_val,
                    best_C, best_ng, best_cw, use_char: bool):
    print("\n" + "="*65)
    print("STAGE 3 – L1 Check (saga, same top config)")
    print("="*65)

    MAX_FEATURES = 150_000
    best_f1, best_model, best_cfg = -1.0, None, {}

    for C in [best_C * 0.5, best_C, best_C * 2.0]:
        C = round(C, 4)
        if use_char:
            model = build_word_char_pipeline(
                C=C, word_ngram_max=best_ng,
                max_features_word=MAX_FEATURES,
                max_features_char=MAX_FEATURES // 3,
                class_weight=best_cw, use_l1=True,
            )
        else:
            model = build_word_pipeline(
                C=C, ngram_max=best_ng, max_features=MAX_FEATURES,
                class_weight=best_cw, use_l1=True,
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        f1  = f1_score(y_val, y_pred, average="macro", labels=LABELS, zero_division=0)
        acc = accuracy_score(y_val, y_pred)
        print(f"  L1  C={C:<6}  val acc={acc:.4f}  macro-F1={f1:.4f}")

        if f1 > best_f1:
            best_f1, best_model, best_cfg = f1, model, {"C": C, "l1_ratio": 1.0}

    print(f"  -> Best L1 config: {best_cfg}  (val macro-F1={best_f1:.4f})")
    return best_model, best_cfg, best_f1


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    X_train_text, X_train_titles, y_train = load_split("train")
    X_val_text,   X_val_titles,   y_val   = load_split("val")
    X_test_text,  X_test_titles,  y_test  = load_split("test")
    print(f"  train={len(X_train_text)}  val={len(X_val_text)}  test={len(X_test_text)}")

    X_train_combined = combine_title_text(X_train_text, X_train_titles)
    X_val_combined   = combine_title_text(X_val_text,   X_val_titles)
    X_test_combined  = combine_title_text(X_test_text,  X_test_titles)

    use_title, use_char = stage1_feature_ablation(
        X_train_text, X_train_combined, y_train,
        X_val_text,   X_val_combined,   y_val,
    )
    X_train = X_train_combined if use_title else X_train_text
    X_val   = X_val_combined   if use_title else X_val_text
    X_test  = X_test_combined  if use_title else X_test_text

    best_model_l2, best_cfg_l2, best_f1_l2 = stage2_sweep(
        X_train, y_train, X_val, y_val, use_char=use_char,
    )

    best_model_l1, best_cfg_l1, best_f1_l1 = stage3_l1_check(
        X_train, y_train, X_val, y_val,
        best_C=best_cfg_l2["C"],
        best_ng=best_cfg_l2["ngram_max"],
        best_cw=best_cfg_l2["class_weight"],
        use_char=use_char,
    )

    if best_f1_l1 > best_f1_l2:
        champion  = best_model_l1
        champ_cfg = {**best_cfg_l2, **best_cfg_l1}
        champ_f1  = best_f1_l1
    else:
        champion  = best_model_l2
        champ_cfg = best_cfg_l2
        champ_f1  = best_f1_l2

    print(f"\n{'='*65}")
    print(f"CHAMPION: {champ_cfg}")
    print(f"  feature: use_title={use_title}, use_char={use_char}")
    print(f"  val macro-F1: {champ_f1:.4f}")
    print(f"{'='*65}")

    # Final evaluation on val + test
    row = evaluate_model(champion, X_val, y_val, X_test, y_test, label="LR_Tuned")

    # Baseline comparison
    print("\n--- Baseline reference ---")
    baseline_path = Path(__file__).parent.parent / "results" / "baseline_summary.csv"
    if baseline_path.exists():
        base_df = pd.read_csv(baseline_path)
        print(base_df.to_string(index=False))

    # Save summary
    summary = pd.DataFrame([{**row, "use_title": use_title, "use_char": use_char, **champ_cfg}])
    summary_path = RESULTS_DIR / "lr_tuned_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved -> {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
