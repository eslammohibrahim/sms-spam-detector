"""Download, clean and split the SMS Spam Collection."""

import re
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "sms.parquet"
URL = "https://huggingface.co/api/datasets/ucirvine/sms_spam/parquet/plain_text/train/0.parquet"
RANDOM_STATE = 42


def download() -> Path:
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset to {RAW_PATH} ...")
        urlretrieve(URL, RAW_PATH)
    return RAW_PATH


def clean_text(text: str) -> str:
    """Lowercase and squash whitespace. Numbers, URLs and symbols stay: in spam they are the signal."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def load_clean(verbose: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(download())
    n0 = len(df)
    df["text"] = df["sms"].map(clean_text)
    df = df[df["text"].str.len() > 0].drop_duplicates(subset="text").reset_index(drop=True)
    if verbose:
        print(f"Messages: {n0:,}, after removing duplicates: {len(df):,} (spam {df['label'].mean():.1%})")
    return df


def split(df: pd.DataFrame):
    """80 / 10 / 10 train / validation / test, stratified by label."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=RANDOM_STATE)
    return train, val, test
