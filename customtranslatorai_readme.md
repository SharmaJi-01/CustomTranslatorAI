# CustomTranslatorAI (Zero-API, Offline Translation Chatbot)

**CustomTranslatorAI** is a 100% offline, **Zero-API**, user-driven AI translation studio. You do **not** need Google Translate, OpenAI, or any paid cloud API keys to run this project.

Instead, **you bring your own data** (a simple CSV file with two columns), and the system automatically cleans it, runs Exploratory Data Analysis (EDA), trains a custom local PyTorch Transformer model with a live progress bar, and lets you translate text offline in a chat interface.

---

## Why Is This Project Important?

In India and around the world, languages and dialects change every **5–10 kilometers**. Standard translation tools (like Google Translate) work well for major languages, but they often fail or have no support for:
* **Local & regional dialects** (e.g., Bhojpuri, Surti Gujarati, Garhwali, Tulu, Rajasthani, etc.)
* **Tribal and low-resource languages**
* **Private / offline environments** where sending data to external APIs is not possible

**CustomTranslatorAI solves this** by putting the power in the user's hands:
1. **No API Keys, No Internet Required:** Everything runs locally on your own computer.
2. **Any Language Pair:** Create custom packs like `english_to_hindi`, `english_to_bhojpuri`, `english_to_gujarati`, or any local dialect.
3. **Human-in-the-Loop Learning:** If the AI makes a mistake in chat, click **Correct** to save the right translation directly into your dataset.

---

## Key Features

* **Isolated Language Pack Manager:** Every language pair has its own folder (`raw`, `processed`, `tokenizer`, `model`). Easy to back up or share by zipping one folder.
* **Single CSV Upload & Auto Column Detection:** Upload any 2-column CSV (such as `source,target` or Kaggle's `English,Hindi`).
* **Automated Data Cleaning & EDA:** Removes empty rows and duplicates, splits data 80/20 (train/validation), and displays live stats.
* **Custom SentencePiece Tokenizer:** Automatically learns sub-word tokens from your uploaded data.
* **Lightweight Local PyTorch Transformer:** Choose between **Ultra Fast**, **Balanced**, or **High Accuracy** presets depending on your CPU/GPU.
* **Live Training Progress Bar:** Real-time WebSocket updates showing `Epoch`, `Train Loss`, `Val Loss`, and `%`.
* **Hybrid Offline Translator:** Combines fast dictionary lookup with your trained PyTorch Transformer model and a repetition stopper.
* **Feedback Loop:** Correct wrong translations right inside the chat UI.

---

## Project Structure

```text
CustomTranslatorAI/
│
├── app.py                        # FastAPI server (API routes, WebSocket training, UI serving)
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
│
├── core/                         # AI & Data Engine
│   ├── __init__.py
│   ├── file_manager.py           # Creates/manages isolated language pack folders
│   ├── data_processor.py         # Cleans CSV, removes duplicates, splits data, generates EDA
│   ├── tokenizer_engine.py       # Trains custom SentencePiece (BPE) tokenizer
│   ├── model_trainer.py          # Lightweight PyTorch Seq2Seq Transformer + live progress
│   └── translator.py             # Offline inference (dictionary fallback + trained model)
│
├── workspace/                    # Auto-generated user data & trained models
│   └── languages/
│       └── english_to_hindi/
│           ├── config.json       # Pack metadata and status
│           ├── raw/              # Uploaded CSV & feedback corrections
│           ├── processed/        # clean_train.csv, clean_val.csv, eda_report.json
│           ├── tokenizer/        # spm.model, spm.vocab
│           └── model/            # best_model.pt, train_log.json
│
└── frontend/                     # Modern Dark Dashboard UI
    ├── index.html
    ├── style.css
    └── script.js
```

---

## How to Install & Run (Windows PowerShell)

### 1. Create and Activate Virtual Environment
```powershell
cd D:\CustomTranslatorAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(Or install directly: `pip install fastapi "uvicorn[standard]" python-multipart websockets pandas numpy torch sentencepiece`)*

### 3. Start the Server
```powershell
uvicorn app:app --reload
```

### 4. Open in Browser
Go to: **`http://127.0.0.1:8000`**

---

## How to Use the App (Step-by-Step)

1. **Create / Load Language Pack (Section 01):**
   * Enter your Source Language (e.g., `English`) and Target Language (e.g., `Hindi`).
   * Click **Create / Load Pack**.
2. **Upload Dataset & Run EDA (Section 02):**
   * Select any 2-column `.csv` file (e.g., `source,target` or `English,Hindi` from Kaggle/Tatoeba).
   * Click **Upload Dataset**.
   * Click **Clean Data & Run EDA** to clean the file and view row counts and train/val split metrics.
3. **Train the Local Model (Section 03):**
   * Choose a preset:
     * **Ultra Fast** (`d_model=128`, 10 epochs) — best for quick tests on CPU.
     * **Balanced** (`d_model=256`, 20 epochs) — default.
     * **High Accuracy** (`d_model=256`, 30 epochs) — best with a GPU or larger dataset.
   * Click **Start Training (Live Progress)** and watch the live progress bar and loss updates.
4. **Chat & Correct Offline (Section 04):**
   * Type a word or sentence and press **Enter** (or click **Translate**).
   * If a translation is wrong, click **Correct**, enter the right translation, and save it directly to your pack's `dictionary.csv`.

---

## CSV Data Format Example

Your CSV only needs **2 columns**:

```csv
source,target
hello,namaste
how are you,aap kaise ho
i want water,mujhe paani chahiye
thank you,dhanyawad
```

> **Tip:** Larger datasets produce better translations. For fast testing on a normal laptop CPU, start with **2,000–5,000 rows**. If you have an NVIDIA GPU, you can comfortably train on **50,000+ rows**.

---

## Future Scope (Phase 2)
* Language Pack switcher dropdown in the UI
* One-click Export/Import (`.zip`) to share trained local language packs
* Optional offline fine-tuning (LoRA) using open-weight models like *IndicTrans2* or *NLLB-200*
* Training loss curve visualization in the dashboard