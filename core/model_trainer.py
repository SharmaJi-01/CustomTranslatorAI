import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Optional, Dict, List, Tuple

import pandas as pd
import sentencepiece as spm
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from core.tokenizer_engine import train_sentencepiece

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
MAX_LEN = 128

# max_tokens / max_sentences = ek batch ki limit (padding ke saath)
PRESETS = {
    "ultra_fast": {"d_model": 128, "layers": 2, "nhead": 4, "ff": 256, "epochs": 10,
                   "max_tokens": 3072, "max_sentences": 96, "lr": 2e-3},
    "balanced": {"d_model": 256, "layers": 3, "nhead": 4, "ff": 512, "epochs": 20,
                 "max_tokens": 2048, "max_sentences": 64, "lr": 1e-3},
    "high_accuracy": {"d_model": 256, "layers": 4, "nhead": 8, "ff": 512, "epochs": 30,
                      "max_tokens": 2048, "max_sentences": 64, "lr": 7e-4},
}
PATIENCE = 4  # itne epochs tak val loss improve na ho to training ruk jayegi


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TinySeq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, dim_ff: int,
                 dropout: float = 0.1, norm_first: bool = False, tie_weights: bool = False):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=dim_ff, dropout=dropout,
            batch_first=True, norm_first=norm_first,
        )
        self.fc_out = nn.Linear(d_model, vocab_size)
        if tie_weights:
            # Input aur output embedding share: kam parameters, chhote data par behtar
            nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
            with torch.no_grad():
                self.embedding.weight[PAD_ID].zero_()
            self.fc_out.weight = self.embedding.weight

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.pos_enc(self.embedding(ids) * math.sqrt(self.d_model))

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        return self.transformer.encoder(self._embed(src), src_key_padding_mask=src == PAD_ID)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        size = tgt.size(1)
        causal = torch.triu(torch.ones(size, size, dtype=torch.bool, device=tgt.device), diagonal=1)
        out = self.transformer.decoder(
            self._embed(tgt), memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt == PAD_ID,
            memory_key_padding_mask=src == PAD_ID,
        )
        return self.fc_out(out)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        return self.decode(tgt, self.encode(src), src)


class TranslationDataset(Dataset):
    """Saara data sirf ek baar tokenize hota hai."""

    def __init__(self, csv_path: Path, sp: spm.SentencePieceProcessor, max_len: int = MAX_LEN):
        df = pd.read_csv(csv_path).dropna(subset=["source", "target"])
        src = sp.encode(df["source"].astype(str).tolist(), out_type=int)
        tgt = sp.encode(df["target"].astype(str).tolist(), out_type=int)
        self.pairs: List[Tuple[List[int], List[int]]] = [
            ([BOS_ID] + s[: max_len - 2] + [EOS_ID], [BOS_ID] + t[: max_len - 2] + [EOS_ID])
            for s, t in zip(src, tgt)
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        return self.pairs[idx]


class LengthBatchSampler:
    """Milti-julti length wale sentences ek batch mein (padding waste kam)."""

    def __init__(self, pairs, max_tokens: int, max_sentences: int, shuffle: bool):
        self.lengths = [(len(s), len(t)) for s, t in pairs]
        self.max_tokens, self.max_sentences, self.shuffle = max_tokens, max_sentences, shuffle
        self.batches = self._build()

    def _build(self):
        # Random tie-break: har epoch mein batch ka mix badalta hai
        order = sorted(range(len(self.lengths)),
                       key=lambda i: (max(self.lengths[i]), random.random() if self.shuffle else i))
        batches, batch = [], []
        for i in order:
            longest = max(self.lengths[i])  # sorted hai, to yahi batch ka max hai
            if batch and (len(batch) >= self.max_sentences or longest * (len(batch) + 1) > self.max_tokens):
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
        if self.shuffle:
            random.shuffle(batches)
        return batches

    def __iter__(self):
        if self.shuffle:
            self.batches = self._build()
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def collate_fn(batch):
    src, tgt = zip(*batch)
    pad = lambda seqs: pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=PAD_ID)
    return pad(src), pad(tgt)


def train_model_with_progress(
    paths: Dict[str, Path],
    preset: str = "balanced",
    progress_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    if not paths["clean_train"].exists():
        raise FileNotFoundError("Pehle 'Clean Data & Run EDA' chalao taaki clean_train.csv ban jaye.")

    preset = preset if preset in PRESETS else "balanced"
    cfg = PRESETS[preset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # 1. Tokenizer har training par naya, taaki naya data aur corrections shamil hon
    train_sentencepiece(paths["clean_train"], paths["tokenizer_dir"], vocab_size=8000)
    spm_bytes = paths["spm_model"].read_bytes()
    sp = spm.SentencePieceProcessor(model_proto=spm_bytes)
    vocab_size = sp.get_piece_size()

    # 2. DataLoaders
    train_ds = TranslationDataset(paths["clean_train"], sp)
    val_ds = TranslationDataset(paths["clean_val"], sp) if paths["clean_val"].exists() else train_ds

    def make_loader(ds, shuffle):
        sampler = LengthBatchSampler(ds.pairs, cfg["max_tokens"], cfg["max_sentences"], shuffle)
        return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_fn, pin_memory=use_amp)

    train_loader = make_loader(train_ds, True)
    val_loader = make_loader(val_ds, False)

    # 3. Model, optimizer, scheduler, loss
    arch = {"vocab_size": vocab_size, "d_model": cfg["d_model"], "nhead": cfg["nhead"],
            "layers": cfg["layers"], "ff": cfg["ff"], "norm_first": True, "tie_weights": True}
    model = TinySeq2SeqTransformer(
        vocab_size, cfg["d_model"], cfg["nhead"], cfg["layers"], cfg["ff"],
        norm_first=True, tie_weights=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98),
                                  weight_decay=0.01, fused=use_amp)
    total_epochs = cfg["epochs"]
    total_steps = total_epochs * len(train_loader) + total_epochs  # thoda margin
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=total_steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.1)
    val_criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")

    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    bad_epochs = 0
    logs = []

    for epoch in range(1, total_epochs + 1):
        started = time.time()
        model.train()
        train_loss_sum = torch.zeros((), device=device)  # har batch par GPU sync nahi
        for src, tgt in train_loader:
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(src, tgt[:, :-1])
                loss = criterion(logits.reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:  # step skip hua to scheduler bhi ruke
                scheduler.step()
            train_loss_sum += loss.detach()

        avg_train_loss = train_loss_sum.item() / max(1, len(train_loader))

        # Validation (per-token average)
        model.eval()
        val_sum, val_tokens = 0.0, 0
        with torch.inference_mode():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_out = tgt[:, 1:]
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(src, tgt[:, :-1])
                    val_sum += val_criterion(logits.reshape(-1, vocab_size), tgt_out.reshape(-1)).item()
                val_tokens += int((tgt_out != PAD_ID).sum())
        avg_val_loss = val_sum / max(1, val_tokens)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            bad_epochs = 0
            # Tokenizer checkpoint ke andar, taaki model aur tokenizer kabhi mismatch na hon
            torch.save({"model_state_dict": model.state_dict(), "config": arch, "spm_model": spm_bytes},
                       paths["best_model"])
        else:
            bad_epochs += 1

        # Warmup ke dauran early stop nahi
        stop_early = bad_epochs >= PATIENCE and epoch >= total_epochs // 2

        payload = {
            "epoch": epoch,
            "total_epochs": total_epochs,
            "progress_percent": 100 if stop_early else int((epoch / total_epochs) * 100),
            "loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "epoch_seconds": round(time.time() - started, 1),
            "preset": preset,
            "device": str(device),
            "status": "training",
        }
        logs.append(payload)
        if progress_callback:
            progress_callback(payload)
        if stop_early:
            break

    with open(paths["train_log"], "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)

    return {"status": "completed", "final_loss": round(best_val_loss, 4), "epochs": len(logs)}
