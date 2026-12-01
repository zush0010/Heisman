# The Heisman Lab V8 — Full-Stack Web App & AI Model Analyst

Full-stack web application combining **The Heisman Lab V8** interactive dashboard (`frontend/index.html`) with a **FastAPI + OpenAI Responses API** backend (`app.py`) backed by a 500-tree Random Forest Heisman prediction model trained on 2009–2025 college football regular-season stats.

## Repository Structure

```
heisman-lab-v8/
├── .gitignore              # Keeps .env and .venv/ out of GitHub
├── .env.example            # Template for environment variables
├── README.md               # Setup and deployment instructions
├── requirements.txt        # Pinned Python dependencies
├── app.py                  # FastAPI server + OpenAI function calling + frontend host
├── data/                   # Exported artifacts from Colab Cell 59
│   ├── final_model.joblib  # Trained RandomForestRegressor
│   ├── pool_2026.csv       # Full 2026 candidate pool (used for percentile recalculations)
│   ├── board_2026.csv      # Pre-filtered 2026 leaderboard (win_pct >= FLOOR)
│   └── summary.json        # Feature list, win_pct_floor, and sklearn metadata
└── frontend/
    └── index.html          # Complete Heisman Lab V8 website + Model Analyst chatbot tab

```

## Part 1: Running Locally on Windows (PowerShell)

1. **Verify the `data/` folder:**
   Ensure all 4 files exported from Colab (`final_model.joblib`, `pool_2026.csv`, `board_2026.csv`, `summary.json`) are placed inside the `data/` directory.

2. **Open PowerShell in the project root folder:**
   Open the `heisman-lab-v8` folder in File Explorer, click the address bar at the top, type `powershell`, and press **Enter**.

   1. Or Shift + Right Click the main folder and open powershell

3. **Allow local virtual environment scripts (one-time setup):**

   ```
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   
   ```

   *(Type `Y` and press Enter if prompted.)*

4. **Create and activate a virtual environment:**

   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   
   ```

   *(You should see `(.venv)` appear at the beginning of your PowerShell prompt.)*

5. **Install dependencies:**

   ```
   pip install -r requirements.txt
   
   ```

6. **Create your `.env` file and add your OpenAI API key:**

   ```
   Copy-Item .env.example .env
   notepad .env
   
   ```

   Paste your key (`OPENAI_API_KEY=sk-...`), save (`Ctrl + S`), and close Notepad.

7. **Start the FastAPI server:**

   ```
   uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   
   ```

8. **Open the website:**
   Visit **`http://127.0.0.1:8000`** in your browser and click the **Model Analyst** tab. The status badge will turn green (`Model Online`) once connected.

## Part 2: Running Locally on macOS / Linux

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY=sk-...
uvicorn app:app --host 127.0.0.1 --port 8000 --reload

```

Then open **`http://127.0.0.1:8000`** in your browser.

## Part 3: Deploying Live on Render.com via GitHub

1. **Push this repository to GitHub:**

   * Verify `.gitignore` includes `.env` and `.venv/` so your API key is never committed.

   * Push `app.py`, `requirements.txt`, `README.md`, `.gitignore`, `.env.example`, `frontend/`, and `data/` to a GitHub repository.

2. **Create a Web Service on Render:**

   * Sign in at [dashboard.render.com](https://www.google.com/search?q=https%3A%2F%2Fdashboard.render.com) with GitHub and click **New + → Web Service**.

   * Select your repository and configure:

     * **Runtime:** `Python 3`

     * **Build Command:** `pip install -r requirements.txt`

     * **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`

     * **Instance Type:** `Free`

3. **Set Environment Variables in Render:**
   Under the **Environment** tab of your Render service, add:

   * `OPENAI_API_KEY`: `sk-your-actual-openai-api-key`

   * `ALLOWED_ORIGINS`: `https://your-service-name.onrender.com`

   * `PYTHON_VERSION`: `3.11.9`

4. **Launch & Weekly Updates:**

   * Once deployed, open your `https://your-service-name.onrender.com` URL. The frontend automatically connects to the same origin.

   * To update stats after weekly games, re-export `site_data.zip` from Colab, replace the 4 files in `data/`, and push to GitHub—Render will automatically redeploy.
  
   * Alternatively go to https://heisman.onrender.com to view the website

