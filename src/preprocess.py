import re
import string
from pathlib import Path

import nltk
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

# temp global to balance all data
CLASS_BALANCE = True

# harcoded these for the time being;w
INPUT_CSV = Path("../data/Qbias/allsides_balanced_news_headlines-texts.csv")
OUTPUT_DIR = Path("../data/processed")

for resource, kind in [
    ("stopwords", "corpora"),
    ("wordnet", "corpora"),
    ("punkt", "tokenizers"),
]:
    try:
        nltk.data.find(f"{kind}/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

LEMMATIZER = WordNetLemmatizer()
STOPWORDS = set(stopwords.words("english")) - {"no", "not", "nor", "never", "against"}

# qbias csv uses "left", "right", and either "center" or "neutral"
LABEL_MAP = {
    "left": "left",
    "right": "right",
    "center": "center",
    "neutral": "center",
}


def clean_text(text: str, lemmatize: bool = True) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    # strip HTML
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    # remove URLs and emails
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
    # remove datelines
    text = re.sub(r"\b[A-Z]{2,}(?:\s[A-Z]{2,})*\s*\(.*?\)\s*[--]", " ", text)
    # remove bylines
    text = re.sub(r"(?i)^by\s+.+?[\n,]", " ", text, flags=re.MULTILINE)
    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # lowercase
    text = text.lower()

    # remove punctuation except apostrophes
    allowed = set(string.ascii_lowercase + string.digits + " '")
    text = "".join(ch if ch in allowed else " " for ch in text)

    # tokenize and remove stopwords. try and lemmatize too
    tokens = text.split()
    if lemmatize:
        tokens = [
            LEMMATIZER.lemmatize(tok)
            for tok in tokens
            if tok not in STOPWORDS and len(tok) > 1
        ]
    else:
        tokens = [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]

    # finish by rejoining!
    return " ".join(tokens)


def find_column(df: pd.DataFrame, candidates: list, required: bool = True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(
            f"Could not find any of {candidates} in columns: {list(df.columns)}"
        )
    return None


def balance_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    min_count = df["label"].value_counts().min()
    balanced = pd.concat(
        [
            group.sample(n=min_count, random_state=seed)
            for _, group in df.groupby("label")
        ]
    )
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def main(lemmatize: bool, random_seed: int) -> None:
    # load csv
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Dataset not found at {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded {len(df):,} rows -- columns: {list(df.columns)}")

    # find the relevant columns
    text_col = find_column(df, ["text", "content", "article", "body"])
    label_col = find_column(
        df, ["bias_rating", "bias", "label", "leaning", "political_leaning"]
    )
    title_col = find_column(df, ["heading", "title"], required=False)

    # normalize labels
    df["label"] = df[label_col].str.strip().str.lower().map(LABEL_MAP)

    before = len(df)
    df = df.dropna(subset=["label"]).copy()
    if len(df) < before:
        print(f"Dropped {before - len(df):,} rows with unrecognized labels")

    # dedup text content
    df = df.drop_duplicates(subset=[text_col]).copy()

    if title_col:
        df = df.drop_duplicates(subset=[title_col]).copy()

    # clean the text with the pipeline I made above
    df["clean_text"] = (df[title_col] + " " + df[text_col]).apply(
        lambda t: clean_text(t, lemmatize=lemmatize)
    )
    df = df[df["clean_text"].str.len() > 20].copy()

    # put the columns back together
    keep = {"label": df["label"], "clean_text": df["clean_text"]}
    if title_col:
        keep["title"] = df[title_col]
    df_final = pd.DataFrame(keep)

    X = df_final["clean_text"]
    y = df_final["label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=random_seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_seed, stratify=y_temp
    )

    splits = {
        "train": df_final.loc[X_train.index],
        "val": df_final.loc[X_val.index],
        "test": df_final.loc[X_test.index],
    }

    # save this to corresponding csv files
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in splits.items():
        if CLASS_BALANCE:
            before_balance = len(split_df)
            split_df = balance_split(split_df, seed=seed)
            print(f"{split_name} balanced. {before_balance} now {len(split_df)}")

        split_df.to_csv(OUTPUT_DIR / f"{split_name}.csv", index=False)

        null_count = split_df["clean_text"].isna().sum()
        empty_count = (split_df["clean_text"].str.len() == 0).sum()

        status = (
            f"WARNING: nulls={null_count} empty={empty_count}"
            if (null_count or empty_count)
            else "ok"
        )
        print(
            f"[{split_name}] {len(split_df):,} articles -- {split_df['label'].value_counts().to_dict()} {status}"
        )


if __name__ == "__main__":
    # TODO: make this an argparse program so we can feed in other args
    seed = 1337
    lemmatize = True
    main(lemmatize, seed)
