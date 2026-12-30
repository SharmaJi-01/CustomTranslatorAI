import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List


class LanguageFileManager:
    """
    Har custom language pair (e.g., en_to_hi) ke liye isolated folder structure,
    raw uploads, processed data, tokenizer, aur model checkpoints manage karta hai.
    """

    def __init__(self, base_dir: str = "workspace/languages"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _get_pack_path(self, pack_id: str) -> Path:
        safe_id = "".join(c for c in pack_id.lower() if c.isalnum() or c in ("_", "-"))
        return self.base_dir / safe_id

    def create_language_pack(self, source_lang: str, target_lang: str, description: str = "") -> Dict:
        pack_id = f"{source_lang.strip().lower()}_to_{target_lang.strip().lower()}"
        pack_dir = self._get_pack_path(pack_id)

        for sub in ["raw", "processed", "tokenizer", "model"]:
            (pack_dir / sub).mkdir(parents=True, exist_ok=True)

        config_path = pack_dir / "config.json"
        if not config_path.exists():
            config = {
                "pack_id": pack_id,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "description": description,
                "created_at": datetime.now().isoformat(),
                "status": "empty",  # empty -> data_uploaded -> cleaned -> training -> ready
                "files": {
                    "dictionary": None,
                    "grammar_rules": None,
                    "parallel_corpus": None,
                },
                "training_config": {
                    "preset": "balanced",  # ultra_fast | balanced | high_accuracy
                    "d_model": 256,
                    "layers": 3,
                    "epochs": 20,
                },
                "stats": {
                    "dictionary_words": 0,
                    "parallel_sentences": 0,
                    "last_loss": None,
                },
            }
            self.save_json(config_path, config)
            return config

        return self.load_json(config_path)

    def list_language_packs(self) -> List[Dict]:
        packs = []
        if not self.base_dir.exists():
            return packs
        for folder in self.base_dir.iterdir():
            config_path = folder / "config.json"
            if folder.is_dir() and config_path.exists():
                packs.append(self.load_json(config_path))
        return packs

    def save_uploaded_file(self, pack_id: str, file_type: str, filename: str, content_bytes: bytes) -> str:
        valid_types = {"dataset", "dictionary", "grammar_rules", "parallel_corpus"}
        if file_type not in valid_types:
            raise ValueError(f"Invalid file_type. Choose from: {valid_types}")

        pack_dir = self._get_pack_path(pack_id)
        if not pack_dir.exists():
            raise FileNotFoundError(f"Language pack '{pack_id}' nahi mila.")

        ext = Path(filename).suffix.lower()
        target_name = f"{file_type}{ext}"
        target_path = pack_dir / "raw" / target_name

        with open(target_path, "wb") as f:
            f.write(content_bytes)

        config_path = pack_dir / "config.json"
        config = self.load_json(config_path)
        config["files"][file_type] = str(target_path)
        config["status"] = "data_uploaded"
        config["updated_at"] = datetime.now().isoformat()
        self.save_json(config_path, config)

        return str(target_path)

    def get_paths(self, pack_id: str) -> Dict[str, Path]:
        pack_dir = self._get_pack_path(pack_id)
        return {
            "root": pack_dir,
            "config": pack_dir / "config.json",
            "raw_dir": pack_dir / "raw",
            "processed_dir": pack_dir / "processed",
            "clean_train": pack_dir / "processed" / "clean_train.csv",
            "clean_val": pack_dir / "processed" / "clean_val.csv",
            "eda_report": pack_dir / "processed" / "eda_report.json",
            "tokenizer_dir": pack_dir / "tokenizer",
            "spm_model": pack_dir / "tokenizer" / "spm.model",
            "model_dir": pack_dir / "model",
            "best_model": pack_dir / "model" / "best_model.pt",
            "train_log": pack_dir / "model" / "train_log.json",
        }

    def update_status(self, pack_id: str, status: str, stats_update: Optional[Dict] = None):
        paths = self.get_paths(pack_id)
        config = self.load_json(paths["config"])
        config["status"] = status
        config["updated_at"] = datetime.now().isoformat()
        if stats_update:
            config["stats"].update(stats_update)
        self.save_json(paths["config"], config)

    def delete_language_pack(self, pack_id: str) -> bool:
        pack_dir = self._get_pack_path(pack_id)
        if pack_dir.exists() and pack_dir.is_dir():
            shutil.rmtree(pack_dir)
            return True
        return False

    @staticmethod
    def save_json(path: Path, data: Dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @staticmethod
    def load_json(path: Path) -> Dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)