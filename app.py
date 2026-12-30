import asyncio
import csv
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, WebSocket, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketDisconnect, WebSocketState

from core.file_manager import LanguageFileManager
from core.data_processor import process_language_pack
from core.model_trainer import train_model_with_progress
from core.translator import OfflineTranslator

# FastAPI app & file manager initialize karo
app = FastAPI(title="CustomTranslatorAI (Zero-API)")
fm = LanguageFileManager()

# Frontend static files (CSS, JS) serve karne ke liye
app.mount("/static", StaticFiles(directory="frontend"), name="static")


# ---------------------------------------------------------
# 1. Frontend UI Route
# ---------------------------------------------------------
@app.get("/")
def serve_ui():
    """Main web dashboard (index.html) serve karta hai."""
    return FileResponse("frontend/index.html")


# ---------------------------------------------------------
# 2. Language Pack Management Routes
# ---------------------------------------------------------
@app.get("/api/packs")
def list_packs():
    """Saare available custom language packs return karta hai."""
    return {"packs": fm.list_language_packs()}


@app.post("/api/packs")
def create_pack(
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    description: str = Form(""),
):
    """Naya language pack folder (raw, processed, tokenizer, model) banata hai."""
    pack = fm.create_language_pack(source_lang, target_lang, description)
    return {"pack": pack}


# ---------------------------------------------------------
# 3. File Upload & EDA Routes
# ---------------------------------------------------------
@app.post("/api/packs/{pack_id}/upload")
async def upload_file(
    pack_id: str,
    file_type: str = Form(...),
    file: UploadFile = File(...),
):
    """User ki dataset.csv, dictionary.csv, grammar_rules.json, ya parallel_corpus.csv save karta hai."""
    try:
        content = await file.read()
        saved_path = fm.save_uploaded_file(pack_id, file_type, file.filename, content)
        return {"message": "File saved", "path": saved_path}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/packs/{pack_id}/process")
def run_eda(pack_id: str):
    """Data cleaning, deduplication, 90/10 split aur eda_report.json generate karta hai."""
    paths = fm.get_paths(pack_id)
    try:
        report = process_language_pack(paths)
        fm.update_status(
            pack_id,
            "cleaned",
            {
                "dictionary_words": report["dictionary_words"],
                "parallel_sentences": report["cleaned_rows"],
            },
        )
        return {"eda_report": report}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------
# 4. Real-Time Model Training (WebSocket)
# ---------------------------------------------------------
@app.websocket("/ws/train/{pack_id}")
async def ws_train(websocket: WebSocket, pack_id: str, preset: str = "balanced"):
    """
    Background thread mein PyTorch Transformer train karta hai aur
    har epoch ka live progress (loss, val_loss, %) UI ko bhejta hai.
    """
    await websocket.accept()
    paths = fm.get_paths(pack_id)
    fm.update_status(pack_id, "training")

    loop = asyncio.get_running_loop()

    def send_cb(payload):
        if websocket.client_state == WebSocketState.CONNECTED:
            asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)

    try:
        result = await loop.run_in_executor(
            None, train_model_with_progress, paths, preset, send_cb
        )
        fm.update_status(pack_id, "ready", {"last_loss": result["final_loss"]})
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        fm.update_status(pack_id, "error")
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json({"status": "error", "message": str(e)})
    finally:
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.close()


# ---------------------------------------------------------
# 5. Offline Translation & Human-in-the-Loop Feedback
# ---------------------------------------------------------
@app.post("/api/packs/{pack_id}/translate")
def translate_text(pack_id: str, text: str = Form(...)):
    """Offline dictionary lookup + trained PyTorch model se translate karta hai."""
    paths = fm.get_paths(pack_id)
    translator = OfflineTranslator(paths)
    return {"source": text, "translation": translator.translate(text)}


@app.post("/api/packs/{pack_id}/feedback")
def save_feedback(
    pack_id: str,
    source: str = Form(...),
    target: str = Form(...),
):
    """User ka corrected translation seedha raw/dictionary.csv mein append karta hai."""
    paths = fm.get_paths(pack_id)
    dict_path: Path = paths["raw_dir"] / "dictionary.csv"
    dict_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = dict_path.exists()
    with open(dict_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists or dict_path.stat().st_size == 0:
            writer.writerow(["source", "target"])
        writer.writerow([source.strip(), target.strip()])

    return {
        "message": "Correction saved!",
        "source": source.strip(),
        "target": target.strip(),
    }