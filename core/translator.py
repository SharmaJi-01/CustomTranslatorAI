from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import sentencepiece as spm
import torch

from core.model_trainer import TinySeq2SeqTransformer, BOS_ID, EOS_ID, MAX_LEN


class OfflineTranslator:
    """
    Hybrid offline translator:
    1) Pehle raw/dataset.csv ya raw/dictionary.csv se exact/word lookup load karta hai.
    2) Agar best_model.pt trained hai, toh PyTorch Transformer se decode karta hai
       (with repetition stopper taaki ek hi word baar-baar na aaye).
    3) Warna word-by-word fallback deta hai.
    """

    def __init__(self, paths: Dict[str, Path]):
        self.paths = paths
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.word_map: Dict[str, str] = {}
        self.sp: Optional[spm.SentencePieceProcessor] = None
        self.model: Optional[TinySeq2SeqTransformer] = None

        self._load_dictionary()
        self._load_model()

    def _load_dictionary(self):
        candidates = [
            self.paths["raw_dir"] / "dictionary.csv",
            self.paths["processed_dir"] / "clean_train.csv",
        ]
        for csv_path in candidates:
            if not csv_path.exists():
                continue
            try:
                df = pd.read_csv(csv_path)
                if {"source", "target"}.issubset(df.columns):
                    cols = ("source", "target")
                elif df.shape[1] >= 2:
                    df = df.iloc[:, :2].copy()
                    df.columns = ["source", "target"]
                    cols = ("source", "target")
                else:
                    continue

                # Sirf chhote words/phrases (max 4 words) ko fast lookup map mein rakho
                for _, row in df.head(5000).iterrows():
                    s = str(row[cols[0]]).strip().lower()
                    t = str(row[cols[1]]).strip()
                    if s and t and len(s.split()) <= 4 and s not in self.word_map:
                        self.word_map[s] = t
            except Exception:
                continue

    def _load_model(self):
        model_path = self.paths["best_model"]
        spm_path = self.paths["spm_model"]
        if not (model_path.exists() and spm_path.exists() and model_path.stat().st_size > 100):
            return

        try:
            ckpt = torch.load(model_path, map_location=self.device)
            cfg = ckpt["config"]

            # Naye checkpoint mein tokenizer andar hota hai; purane ke liye spm.model file
            if "spm_model" in ckpt:
                self.sp = spm.SentencePieceProcessor(model_proto=ckpt["spm_model"])
            else:
                self.sp = spm.SentencePieceProcessor()
                self.sp.load(str(spm_path))

            self.model = TinySeq2SeqTransformer(
                vocab_size=cfg["vocab_size"],
                d_model=cfg["d_model"],
                nhead=cfg["nhead"],
                num_layers=cfg["layers"],
                dim_ff=cfg["ff"],
                norm_first=cfg.get("norm_first", False),
                tie_weights=cfg.get("tie_weights", False),
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
        except Exception:
            self.model = None

    def _model_translate(self, text: str, max_len: int = 48) -> str:
        src_ids = [BOS_ID] + self.sp.encode(text, out_type=int)[: MAX_LEN - 2] + [EOS_ID]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        tgt_ids = [BOS_ID]

        repeat_count = 0
        last_id = None

        with torch.inference_mode():
            memory = self.model.encode(src_tensor)  # encoder sirf ek baar
            for _ in range(max_len):
                tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long, device=self.device)
                logits = self.model.decode(tgt_tensor, memory, src_tensor)
                next_id = int(logits[0, -1].argmax().item())

                if next_id == EOS_ID:
                    break

                # Repetition stopper: agar same token 3 baar lagatar aaye toh rok do
                if next_id == last_id:
                    repeat_count += 1
                    if repeat_count >= 2:
                        break
                else:
                    repeat_count = 0
                    last_id = next_id

                tgt_ids.append(next_id)

        decoded = self.sp.decode(tgt_ids[1:]).strip()
        return decoded

    def translate(self, text: str) -> str:
        clean = text.strip()
        if not clean:
            return ""

        lower = clean.lower()
        if lower in self.word_map:
            return self.word_map[lower]

        if self.model is not None and self.sp is not None:
            result = self._model_translate(clean)
            if result:
                return result

        # Fallback: word-by-word lookup
        words = clean.split()
        translated = [self.word_map.get(w.lower().strip(".,!?"), w) for w in words]
        return " ".join(translated)