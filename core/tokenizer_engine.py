from pathlib import Path
import pandas as pd


def train_sentencepiece(train_csv: Path, tokenizer_dir: Path, vocab_size: int = 8000) -> Path:
    """
    User ke data par custom SentencePiece (BPE) tokenizer train karta hai.
    Chhote dataset par vocab size apne aap chhota ho jata hai.
    """
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = tokenizer_dir / "temp_corpus.txt"

    df = pd.read_csv(train_csv)
    all_lines = []
    with open(corpus_txt, "w", encoding="utf-8") as f:
        for col in ("source", "target"):
            for line in df[col].dropna().astype(str):
                clean = line.strip()
                if clean:
                    all_lines.append(clean)
                    f.write(clean + "\n")

    model_prefix = str(tokenizer_dir / "spm")
    try:
        import sentencepiece as spm
        spm.SentencePieceTrainer.train(
            input=str(corpus_txt),
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            hard_vocab_limit=False,  # chhote data par vocab apne aap chhota ho jata hai
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
        )
    finally:
        if corpus_txt.exists():
            corpus_txt.unlink()

    return tokenizer_dir / "spm.model"