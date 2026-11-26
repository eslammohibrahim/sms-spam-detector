import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import data  # noqa: E402


def test_clean_text_keeps_money_and_numbers():
    assert data.clean_text("WIN £1000   NOW!\n") == "win £1000 now!"


def test_load_clean_drops_duplicates_and_empty(monkeypatch, tmp_path):
    raw = pd.DataFrame({"sms": ["Hi there", "hi  there", " ", "FREE entry txt WIN"], "label": [0, 0, 0, 1]})
    path = tmp_path / "sms.parquet"
    raw.to_parquet(path)
    monkeypatch.setattr(data, "download", lambda: path)
    df = data.load_clean()
    assert df["text"].tolist() == ["hi there", "free entry txt win"]


def test_split_is_stratified_and_disjoint():
    df = pd.DataFrame({"text": [f"msg {i}" for i in range(200)], "label": [1] * 40 + [0] * 160})
    train, val, test = data.split(df)
    assert (len(train), len(val), len(test)) == (160, 20, 20)
    assert test["label"].sum() == 4
    assert not set(train["text"]) & set(test["text"])
