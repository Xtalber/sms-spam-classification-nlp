"""Data loader for SMS Spam Classification (UCI SMS Spam Collection)."""
from pathlib import Path
import zipfile
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    raw_txt = base / "SMSSpamCollection"
    if not raw_txt.exists():
        zip_path = base / "smsspamcollection.zip"
        if not zip_path.exists():
            resp = requests.get(URL, timeout=60)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("SMSSpamCollection", base)
    df = pd.read_csv(raw_txt, sep="\t", header=None, names=["label", "text"])
    df["label_num"] = df["label"].map(lambda x: 1 if x == "spam" else 0)
    return df[["text", "label_num"]], "label_num"
