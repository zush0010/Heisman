# The Heisman Lab V8 — Full Stack Web App & AI Analyst API

Complete repository combining **The Heisman Lab V8** interactive frontend (`frontend/index.html`) with a FastAPI + OpenAI Responses API backend (`app.py`) backed by your 500-tree Random Forest model.

## Repository Structure

```text
heisman-lab/
├── .gitignore
├── .env.example
├── README.md
├── requirements.txt
├── app.py                  # FastAPI server + OpenAI function calling + static frontend host
├── data/                   # Extract Colab's site_data.zip files here
│   ├── final_model.joblib
│   ├── pool_2026.csv
│   ├── board_2026.csv
│   └── summary.json
└── frontend/
    └── index.html          # Complete Heisman Lab V8 site + Model Analyst chatbot tab
```

## Quick Start (Any PC)

1. **Add Exported Model Artifacts:** Unzip `site_data.zip` from Cell 59 of your Colab notebook into `data/` so `final_model.joblib`, `pool_2026.csv`, `board_2026.csv`, and `summary.json` sit inside `data/`.
2. **Verify `scikit-learn` Version:** Check `"sklearn_version"` in `data/summary.json` and update `requirements.txt` if your Colab runtime used a different version.
3. **Create Virtual Environment & Install Packages:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. **Configure API Key:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your `OPENAI_API_KEY`.
5. **Run the Full Stack App:**
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open **http://127.0.0.1:8000** in your browser to view the complete Heisman Lab V8 website with the live **Model Analyst** chatbot already connected.
