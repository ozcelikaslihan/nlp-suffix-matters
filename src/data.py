"""Dataset loading: WMT16 English-Turkish news test set (newstest2016).

We download the official test split, keep sentences of normal length,
and sample 100 test pairs + 20 dev pairs with a fixed seed."""
import random

import pandas as pd
import requests

from config import DATA_DIR, N_TEST, N_DEV, SAMPLE_SEED, MIN_WORDS, MAX_WORDS

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _fetch_split(split: str):
    """Return a list of (english, turkish) pairs for a WMT16 tr-en split."""
    try:  # 1) Hugging Face `datasets` library (if installed)
        from datasets import load_dataset
        ds = load_dataset("wmt/wmt16", "tr-en", split=split)
        return [(r["translation"]["en"], r["translation"]["tr"]) for r in ds]
    except Exception as e:  # 2) plain HTTP fallback, no extra dependency
        print(f"[data] `datasets` not usable ({type(e).__name__}); using the HF rows API")
    pairs, offset = [], 0
    while True:
        r = requests.get(HF_ROWS_API, timeout=60, params=dict(
            dataset="wmt/wmt16", config="tr-en", split=split, offset=offset, length=100))
        r.raise_for_status()
        rows = r.json().get("rows", [])
        if not rows:
            break
        pairs += [(x["row"]["translation"]["en"], x["row"]["translation"]["tr"]) for x in rows]
        offset += len(rows)
    return pairs


def _clean(pairs):
    seen, out = set(), []
    for en, tr in pairs:
        en, tr = en.strip(), tr.strip()
        n_en, n_tr = len(en.split()), len(tr.split())
        if not (MIN_WORDS <= n_en <= MAX_WORDS):
            continue
        if not (0.5 <= n_tr / n_en <= 1.5):   # drop badly aligned pairs
            continue
        if en in seen:
            continue
        seen.add(en)
        out.append((en, tr))
    return out


def prepare():
    test_pairs = _clean(_fetch_split("test"))
    dev_pairs = _clean(_fetch_split("validation"))
    rng = random.Random(SAMPLE_SEED)
    test = rng.sample(test_pairs, N_TEST)
    dev = rng.sample(dev_pairs, N_DEV)
    for name, rows in (("test", test), ("dev", dev)):
        df = pd.DataFrame(rows, columns=["src", "ref"])
        df.insert(0, "id", [f"{name}-{i:03d}" for i in range(len(df))])
        df.to_csv(DATA_DIR / f"{name}.csv", index=False, encoding="utf-8")
        print(f"[data] saved {len(df)} pairs -> data/{name}.csv")


def load(split: str = "test") -> pd.DataFrame:
    path = DATA_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python 01_prepare_data.py` first")
    return pd.read_csv(path, encoding="utf-8", keep_default_na=False)
