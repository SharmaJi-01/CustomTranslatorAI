import json
from pathlib import Path
from typing import Dict
import pandas as pd


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().split())


def _read_pairs(path: Path) -> pd.DataFrame:
    """CSV padhta hai aur source/target columns auto-detect karta hai."""
    df = pd.read_csv(path)
    if {"source", "target"}.issubset(df.columns):
        return df[["source", "target"]].copy()
    if df.shape[1] >= 2:
        df = df.iloc[:, :2].copy()
        df.columns = ["source", "target"]
        return df
    raise ValueError("CSV mein kam se kam 2 columns hone chahiye (e.g. source,target ya English,Hindi).")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source"] = df["source"].map(clean_text)
    df["target"] = df["target"].map(clean_text)
    return df[(df["source"] != "") & (df["target"] != "")]


def process_language_pack(paths: Dict[str, Path], max_rows: int = 5000) -> Dict:
    """
    Uploaded CSV aur feedback corrections ko read karta hai.
    Columns 'source,target' na hon to pehle 2 columns ko automatically
    source aur target maan leta hai (e.g. English, Hindi from Kaggle).
    """
    raw_dir = paths["raw_dir"]
    csv_files = [
        raw_dir / "dataset.csv",
        raw_dir / "parallel_corpus.csv",
        raw_dir / "dictionary.csv",
    ]

    existing = [p for p in csv_files if p.exists()]
    if not existing:
        raise ValueError("Koi CSV file nahi mili. Pehle 'dataset.csv' upload karo.")

    # Main data + feedback corrections (dictionary.csv) dono training mein jate hain
    main_files = [p for p in existing if p.name != "dictionary.csv"]
    corrections_file = raw_dir / "dictionary.csv"

    main_df = pd.concat([_read_pairs(p) for p in main_files]) if main_files else _read_pairs(corrections_file)
    fixes = _read_pairs(corrections_file) if main_files and corrections_file.exists() else main_df.iloc[:0]

    initial_rows = len(main_df) + len(fixes)
    main_df = _clean(main_df).drop_duplicates(subset=["source", "target"])
    fixes = _clean(fixes).drop_duplicates(subset=["source"], keep="last")
    # Jis sentence ka correction hai, uska purana translation hata do
    main_df = main_df[~main_df["source"].isin(fixes["source"])]

    # Pehle shuffle, phir cap, taaki file ke sirf shuru ke rows na aayen
    main_df = main_df.sample(frac=1.0, random_state=42).head(max_rows).reset_index(drop=True)

    # 90/10 split: chhote data mein training ke liye zyada rows
    split_idx = max(1, int(len(main_df) * 0.9))
    train_df = pd.concat([main_df.iloc[:split_idx], fixes]).reset_index(drop=True)
    val_df = main_df.iloc[split_idx:] if split_idx < len(main_df) else main_df.iloc[:1]
    df = pd.concat([train_df, val_df])

    paths["processed_dir"].mkdir(parents=True, exist_ok=True)
    train_df.to_csv(paths["clean_train"], index=False, encoding="utf-8")
    val_df.to_csv(paths["clean_val"], index=False, encoding="utf-8")

    # Chhote words (1-2 words) ko dictionary count maano
    dict_words = int((df["source"].str.split().str.len() <= 2).sum())

    report = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df),
        "removed_duplicates_or_empty": initial_rows - len(df),
        "dictionary_words": dict_words,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "avg_source_len_words": round(float(df["source"].str.split().str.len().mean()), 2),
        "avg_target_len_words": round(float(df["target"].str.split().str.len().mean()), 2),
    }

    with open(paths["eda_report"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report