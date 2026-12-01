import json
import os
import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is missing from environment variables or .env file.")

client = OpenAI()

# Load exported Colab artifacts once at startup
model = joblib.load("data/final_model.joblib")
pool_df = pd.read_csv("data/pool_2026.csv")
board_df = pd.read_csv("data/board_2026.csv")
with open("data/summary.json") as f:
    summary = json.load(f)

FINAL_FEATURES = summary["final_features"]
WIN_PCT_FLOOR = summary["win_pct_floor"]
LOSO_WINNERS = summary.get("loso", {}).get("winners", 11)
LOSO_OF = summary.get("loso", {}).get("of", 17)
SEASONS = summary.get("seasons", [2009, 2025])

SYSTEM_INSTRUCTIONS = (
    "You are the official AI analyst for a custom 2026 Heisman Trophy prediction model "
    f"(Random Forest trained on 2009–2025 seasons; LOSO accuracy: {LOSO_WINNERS}/{LOSO_OF} winners). "
    "The model outputs 'predicted_vote_share' (0.0 to 1.0 scale, where 1.0 equals the season's top vote-getter) "
    f"and enforces a historical team win_pct floor of {WIN_PCT_FLOOR}. "
    "Always call get_heisman_leaderboard or simulate_heisman_player before answering questions about rankings, odds, or what-if scenarios. "
    "Note when relevant that non-QBs are historically undervalued by raw vote-share models (use position_filter='NON-QB' for the non-QB lane)."
)


# --- Model Tools ---
def get_heisman_leaderboard(position_filter: str | None = None, top_n: int = 5) -> dict:
    df = board_df.copy()
    if position_filter:
        pos = position_filter.upper()
        df = df[df["position"] != "QB"] if pos == "NON-QB" else df[df["position"] == pos]

    cols = [
        "rank", "player", "position", "team", "team_wins", "team_losses",
        "total_yards", "total_TD", "passing_INT", "late_losses", "predicted_vote_share"
    ]
    return {
        "win_pct_floor": WIN_PCT_FLOOR,
        "candidates": df[cols].head(top_n).to_dict(orient="records"),
    }


def simulate_heisman_player(
    player_name: str,
    passing_yds: float | None = None,
    passing_td: float | None = None,
    passing_int: float | None = None,
    rushing_yds: float | None = None,
    rushing_td: float | None = None,
    receiving_yds: float | None = None,
    receiving_td: float | None = None,
    win_pct: float | None = None,
    late_losses: int | None = None,
) -> dict:
    sim = pool_df.copy()
    matches = sim[sim["player"].str.lower() == player_name.strip().lower()]
    if matches.empty:
        matches = sim[sim["player"].str.lower().str.contains(player_name.strip().lower(), na=False)]
    if matches.empty:
        return {"error": f"Player '{player_name}' not found in the 2026 candidate pool."}

    idx = matches.index[0]
    matched_name = sim.loc[idx, "player"]
    baseline_score = float(model.predict(sim.loc[[idx], FINAL_FEATURES])[0])

    overrides = {
        "passing_YDS": passing_yds,
        "passing_TD": passing_td,
        "passing_INT": passing_int,
        "rushing_YDS": rushing_yds,
        "rushing_TD": rushing_td,
        "receiving_YDS": receiving_yds,
        "receiving_TD": receiving_td,
        "win_pct": win_pct,
        "late_losses": late_losses,
    }
    applied = {}
    for col, val in overrides.items():
        if val is not None:
            sim.loc[idx, col] = val
            applied[col] = val

    sim.loc[idx, "total_yards"] = sim.loc[idx, "passing_YDS"] + sim.loc[idx, "rushing_YDS"] + sim.loc[idx, "receiving_YDS"]
    sim.loc[idx, "total_TD"] = sim.loc[idx, "passing_TD"] + sim.loc[idx, "rushing_TD"] + sim.loc[idx, "receiving_TD"]
    sim["total_yards_pct"] = sim["total_yards"].rank(pct=True)
    sim["total_TD_pct"] = sim["total_TD"].rank(pct=True)

    sim["sim_score"] = model.predict(sim[FINAL_FEATURES])
    eligible = sim[sim["win_pct"] >= WIN_PCT_FLOOR].sort_values("sim_score", ascending=False).reset_index(drop=True)

    new_score = float(sim.loc[idx, "sim_score"])
    passes_floor = bool(sim.loc[idx, "win_pct"] >= WIN_PCT_FLOOR)
    new_rank = int(eligible[eligible["player"] == matched_name].index[0] + 1) if passes_floor else None
    row = sim.loc[idx]

    return {
        "player": matched_name,
        "team": row["team"],
        "position": row["position"],
        "applied_overrides": applied,
        "baseline_predicted_vote_share": round(baseline_score, 4),
        "simulated_predicted_vote_share": round(new_score, 4),
        "change": round(new_score - baseline_score, 4),
        "passes_win_pct_floor": passes_floor,
        "win_pct_floor": WIN_PCT_FLOOR,
        "simulated_board_rank": new_rank,
        "stats_used_12game_pace": {
            "total_yards": round(float(row["total_yards"]), 1),
            "total_TD": round(float(row["total_TD"]), 1),
            "passing_INT": round(float(row["passing_INT"]), 1),
            "win_pct": round(float(row["win_pct"]), 3),
            "late_losses": int(row["late_losses"]),
        },
    }


TOOL_REGISTRY = {
    "get_heisman_leaderboard": get_heisman_leaderboard,
    "simulate_heisman_player": simulate_heisman_player,
}

TOOLS = [
    {
        "type": "function",
        "name": "get_heisman_leaderboard",
        "description": "Gets the current 2026 Heisman Trophy rankings from our Random Forest model.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "position_filter": {"type": ["string", "null"], "enum": ["QB", "RB", "WR", "NON-QB", None]},
                "top_n": {"type": "integer"},
            },
            "required": ["position_filter", "top_n"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "simulate_heisman_player",
        "description": "Predicts a player's 2026 Heisman vote share and rank with optional 'what-if' overrides.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "player_name": {"type": "string"},
                "passing_yds": {"type": ["number", "null"]},
                "passing_td": {"type": ["number", "null"]},
                "passing_int": {"type": ["number", "null"]},
                "rushing_yds": {"type": ["number", "null"]},
                "rushing_td": {"type": ["number", "null"]},
                "receiving_yds": {"type": ["number", "null"]},
                "receiving_td": {"type": ["number", "null"]},
                "win_pct": {"type": ["number", "null"]},
                "late_losses": {"type": ["integer", "null"]},
            },
            "required": [
                "player_name", "passing_yds", "passing_td", "passing_int",
                "rushing_yds", "rushing_td", "receiving_yds", "receiving_td",
                "win_pct", "late_losses",
            ],
            "additionalProperties": False,
        },
    },
]


# --- FastAPI Setup ---
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="The Heisman Lab V8 API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:5500,http://127.0.0.1:8000,null").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    previous_response_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    response_id: str


@app.get("/")
def serve_frontend():
    return FileResponse("frontend/index.html")


@app.get("/api/watchlist")
def get_watchlist():
    sim = pool_df.copy()
    sim["live_score"] = model.predict(sim[FINAL_FEATURES])
    # Merge actual season stats/records from board_df when available
    board_lookup = {}
    if "player" in board_df.columns:
        for _, r in board_df.iterrows():
            board_lookup[str(r["player"]).strip().lower()] = r.to_dict()

    rows = []
    for _, r in sim.iterrows():
        name = str(r["player"])
        b = board_lookup.get(name.strip().lower(), {})
        tw = b.get("team_wins", r.get("team_wins"))
        tl = b.get("team_losses", r.get("team_losses"))
        if pd.notna(tw) and pd.notna(tl):
            rec = f"{int(tw)}-{int(tl)}"
        elif pd.notna(r.get("win_pct")):
            wins = int(round(float(r["win_pct"]) * 12))
            rec = f"{wins}-{12 - wins}"
        else:
            rec = "Not verified"

        td_val = b.get("total_TD", r.get("total_TD", 0))
        yds_val = b.get("total_yards", r.get("total_yards", 0))
        int_val = b.get("passing_INT", r.get("passing_INT"))
        score_val = b.get("predicted_vote_share", r.get("live_score", 0.0))

        rows.append({
            "player": name,
            "team": str(r["team"]),
            "position": str(r["position"]),
            "record": rec,
            "td": int(round(float(td_val))) if pd.notna(td_val) else 0,
            "yards": int(round(float(yds_val))) if pd.notna(yds_val) else 0,
            "ints": int(round(float(int_val))) if pd.notna(int_val) and str(r["position"]) == "QB" else None,
            "score": round(float(score_val), 4) if pd.notna(score_val) else 0.0,
        })

    rows.sort(key=lambda x: x["score"], reverse=True)
    return {"players": rows}


@app.get("/api/health")
def health_check():
    return {"status": "ok", "seasons": SEASONS, "win_pct_floor": WIN_PCT_FLOOR}


@app.post("/api/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
def chat_endpoint(request: Request, req: ChatRequest):
    try:
        response = client.responses.create(
            model="gpt-5.1",
            instructions=SYSTEM_INSTRUCTIONS,
            input=req.message,
            tools=TOOLS,
            previous_response_id=req.previous_response_id,
        )

        tool_outputs = []
        for item in response.output:
            if item.type == "function_call":
                args = json.loads(item.arguments)
                result = TOOL_REGISTRY[item.name](**args)
                tool_outputs.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(result),
                })

        if tool_outputs:
            response = client.responses.create(
                model="gpt-5.1",
                instructions=SYSTEM_INSTRUCTIONS,
                input=tool_outputs,
                tools=TOOLS,
                previous_response_id=response.id,
            )

        return ChatResponse(reply=response.output_text, response_id=response.id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

index_updated
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>The Heisman Lab V8</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
:root{--bg:#09111c;--gold:#e7c37e;--text:#eaf0f8;--muted:#9fb0c5;--line:#ffffff16;--green:#7bd2ae;--red:#ff8d87}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:radial-gradient(circle at 0% 0%,#23334b 0%,transparent 33%),radial-gradient(circle at 100% 0%,#46331f 0%,transparent 28%),var(--bg);color:var(--text);font:15px/1.6 Inter,system-ui,sans-serif}a{color:inherit}header{position:sticky;top:0;z-index:40;background:rgba(7,12,20,.82);backdrop-filter:blur(18px);border-bottom:1px solid var(--line);padding:14px 22px;display:flex;align-items:center;gap:18px;flex-wrap:wrap}.brand{font-weight:900;letter-spacing:2px;color:var(--gold);font-size:18px;white-space:nowrap}nav{display:flex;gap:8px;flex-wrap:wrap}nav button{border:1px solid transparent;background:transparent;color:#b7c4d5;padding:9px 12px;border-radius:999px;font:700 12px Inter,sans-serif;cursor:pointer;letter-spacing:.08em;text-transform:uppercase}nav button:hover{border-color:#ffffff1a;background:#ffffff05}nav button.active{background:linear-gradient(180deg,#f1d398,#d6a85f);color:#111824}main{max-width:1380px;margin:0 auto;padding:24px 24px 60px}section{display:none}section.active{display:block}.hero{min-height:480px;border:1px solid var(--line);border-radius:26px;overflow:hidden;position:relative;background:linear-gradient(90deg,#08101add 0%,#08101af2 35%,#08101a66 60%,#08101a8c 100%),url('https://upload.wikimedia.org/wikipedia/commons/2/26/Darrell_K_Royal-Texas_Memorial_Stadium_at_Night.jpg') center/cover;display:flex;align-items:flex-end}.heroContent{padding:40px;max-width:760px}.eyebrow{color:var(--gold);letter-spacing:.24em;font-size:11px;font-weight:800;text-transform:uppercase}h1{font-size:clamp(48px,7vw,100px);line-height:.92;letter-spacing:-.07em;margin:10px 0 16px;font-weight:900}h2{font-size:clamp(28px,3.8vw,48px);line-height:1;letter-spacing:-.04em;margin:0 0 10px}p.lead{font-size:18px;color:#d5dde7;max-width:580px}.topline{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:26px 0 14px;flex-wrap:wrap}.topline h3{margin:0;font-size:28px;letter-spacing:-.04em}.sub{color:var(--muted);font-size:13px}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin:20px 0 26px}.card{background:linear-gradient(160deg,rgba(21,34,53,.96),rgba(12,20,31,.96));border:1px solid var(--line);border-radius:22px;padding:20px;box-shadow:0 18px 40px rgba(0,0,0,.28)}.stat .big{font-size:42px;font-weight:900;letter-spacing:-.06em;color:var(--gold)}.row{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}.span6{grid-column:span 6}.span12{grid-column:span 12}.boardWrap{overflow:auto}table{width:100%;border-collapse:collapse}th,td{padding:14px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.18em}tbody tr:hover{background:#ffffff05}.scoreWrap{min-width:130px}.bar{margin-top:6px;height:8px;border-radius:999px;background:#ffffff10;overflow:hidden}.bar i{display:block;height:100%;background:linear-gradient(90deg,#a97737,#efcf92)}.grid10{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}.playerCard{position:relative;overflow:hidden;min-height:330px;border-radius:24px;background:linear-gradient(180deg,#0000 0%,#08111cd9 64%),linear-gradient(140deg,var(--pc),#0f1b2a 78%);border:1px solid var(--line);padding:0;box-shadow:0 18px 45px rgba(0,0,0,.35)}.playerBanner{height:170px;background:linear-gradient(0deg,#08111cb0,#08111c10),var(--bgimg) center/cover}.playerInner{padding:18px;position:relative}.logo{width:36px;height:36px;object-fit:contain;border-radius:999px;background:#fff;padding:4px}.rankBadge{position:absolute;top:16px;right:16px;background:#0009;border:1px solid #ffffff20;color:#fff;border-radius:999px;padding:8px 10px;font-weight:800}.portrait{position:absolute;right:16px;top:-48px;width:94px;height:94px;border-radius:18px;background:linear-gradient(180deg,#fff,#dfe7f2);display:flex;align-items:center;justify-content:center;border:4px solid #101926;overflow:hidden;box-shadow:0 10px 30px rgba(0,0,0,.45)}.portrait img{width:100%;height:100%;object-fit:contain}.portrait .initial{font-weight:900;color:#111;font-size:30px;letter-spacing:-.04em}.meta{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.pill{display:inline-flex;align-items:center;gap:6px;padding:7px 10px;border-radius:999px;background:#ffffff08;border:1px solid #ffffff12;color:#d8e0ea;font-size:12px}.score{font-size:38px;font-weight:900;letter-spacing:-.06em;color:var(--gold)}.muted{color:var(--muted)}.clickable{cursor:pointer}.clickable:hover{transform:translateY(-2px)}.profileHero{display:grid;grid-template-columns:1.1fr .9fr;gap:18px}.coverPanel{min-height:360px;background:linear-gradient(180deg,#0000,#08111cea 70%),var(--cover) center/cover;border-radius:22px;position:relative;overflow:hidden;padding:24px;border:1px solid var(--line)}.coverShade{position:absolute;inset:0;background:linear-gradient(180deg,#09111c10,#09111cf2)}.coverText{position:absolute;left:24px;bottom:24px;right:24px}.profileStats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}.profileStat{background:#ffffff08;border:1px solid #ffffff12;border-radius:18px;padding:16px}.profileStat .v{font-size:30px;font-weight:900;letter-spacing:-.06em;color:var(--gold)}.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}select{width:100%;background:#0e1724;color:var(--text);border:1px solid #2b3b50;border-radius:14px;padding:13px}.compareCols{display:grid;grid-template-columns:1fr 1fr;gap:18px}.miniHero{height:220px;border-radius:22px;overflow:hidden;position:relative;padding:18px;border:1px solid var(--line);background:linear-gradient(180deg,#0000,#08111cec 70%),var(--bgimg) center/cover}.miniInfo{position:absolute;left:18px;right:18px;bottom:18px}.duelRow{margin:14px 0}.duelRow strong{display:block;margin-bottom:5px}.duelPair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.duelPair .cell{background:#ffffff06;border:1px solid #ffffff12;border-radius:14px;padding:12px}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}.legendCard{min-height:320px;border-radius:24px;overflow:hidden;position:relative;background:linear-gradient(180deg,#0000,#08111ce8 70%),var(--bgimg) center/cover;border:1px solid var(--line);padding:20px;display:flex;align-items:flex-end}.legendCard .copy{position:relative;z-index:2}.legendCard::after{content:'';position:absolute;inset:0;background:linear-gradient(180deg,#08111c10,#08111cf0)}.legendCard *{position:relative;z-index:2}.legendPanel{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}.legendDetail{min-height:340px}.marketGrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}.marketCard{padding:0;overflow:hidden}.marketTop{padding:18px 18px 14px;background:linear-gradient(140deg,#1b283b,#0d1520)}.marketBody{padding:16px 18px 20px}.marketBody .line{display:flex;justify-content:space-between;gap:10px;padding:10px 0;border-bottom:1px solid var(--line)}.srcBtn{display:inline-flex;align-items:center;gap:8px;margin-top:14px;padding:10px 12px;border-radius:12px;border:1px solid #ffffff18;background:#ffffff08;color:#fff;text-decoration:none;font-weight:700}.note{border-left:3px solid var(--gold);padding:14px 16px;background:#e7c37e10;border-radius:10px;color:#d6dee9}.challengeWrap{display:grid;grid-template-columns:1fr .9fr;gap:18px}.blindPair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.blindCard{min-height:290px;display:flex;flex-direction:column;justify-content:end;position:relative;overflow:hidden;background:linear-gradient(180deg,#0000,#08111ce8 68%),url('https://upload.wikimedia.org/wikipedia/commons/thumb/5/54/American_football_quarterback.jpg/640px-American_football_quarterback.jpg') center/cover;border-radius:24px;border:1px solid var(--line);padding:20px}.blindCard.alt{background:linear-gradient(180deg,#0000,#08111ce8 68%),url('https://upload.wikimedia.org/wikipedia/commons/thumb/2/29/American_football_running_back.jpg/640px-American_football_running_back.jpg') center/cover}.blindCard .label{position:absolute;top:18px;left:18px;background:#0009;padding:7px 10px;border-radius:999px;border:1px solid #ffffff20;font-weight:800}.blindActions{display:flex;justify-content:space-between;gap:10px;margin-top:18px;flex-wrap:wrap}.btn{appearance:none;border:0;border-radius:14px;padding:12px 15px;font-weight:800;letter-spacing:.04em;cursor:pointer;background:#ffffff0c;color:#fff;border:1px solid #ffffff14}.btn.gold{background:linear-gradient(180deg,#f1d398,#d6a85f);color:#111824}.reveal{margin-top:16px}.backtestGrid{display:grid;grid-template-columns:1.1fr .9fr;gap:18px}.missList .miss{padding:14px 0;border-bottom:1px solid var(--line)}.chartLine{margin:18px 0}.chartLine .head{display:flex;justify-content:space-between;gap:12px;margin-bottom:6px}.methodList{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.methodList .card h4{margin:0 0 8px;font-size:18px}footer{margin-top:34px;padding-top:20px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}@media (max-width:1000px){.row,.profileHero,.compareCols,.legendPanel,.challengeWrap,.backtestGrid{display:block}.span6,.span12{grid-column:auto}.coverPanel,.legendDetail,.card,.miniHero{margin-bottom:16px}}@media (max-width:760px){main{padding:16px 16px 52px}.hero{min-height:420px}.heroContent{padding:24px}h1{font-size:58px}.blindPair,.split,.duelPair{grid-template-columns:1fr}nav button{padding:8px 9px;font-size:11px}header{padding:12px}.portrait{width:78px;height:78px;top:-40px}} .playerBanner{height:235px;background:#192638!important;position:relative}.playerBanner img{width:100%;height:100%;object-fit:cover;object-position:center 35%}.photoCredit{display:inline-block;font-size:11px;color:#b8c5d6;margin-top:10px}.coverPanel,.miniHero{scroll-margin-top:100px;background-color:#182435}.blindCard,.blindCard.alt{background:linear-gradient(135deg,#23364d,#111b29);cursor:pointer}.blindCard.selected{outline:3px solid var(--gold)}[role=button]:focus-visible{outline:3px solid var(--gold)}.legendCard{cursor:pointer;background-color:#26374b}.playerCard{min-height:400px} 
body{background:#090f19}header{padding:15px 3%;justify-content:space-between}.brand{font-size:20px}nav{gap:2px}nav button{font-size:12px;padding:10px 12px}.full{background:none;border:1px solid #e7c37e66;color:#e7c37e;padding:9px 12px;border-radius:8px;cursor:pointer;font-weight:700}main{max-width:1480px;padding:22px 36px 60px}section:not(#race)>h1{font-size:clamp(45px,6vw,78px);margin:12px 0 24px} .hero{min-height:420px;border-radius:14px}.heroContent{padding:46px} .hero p{font-size:22px}.card{border-radius:14px;box-shadow:none}.stat .big{font-size:52px}.sub,.muted{color:#bac6d5} .note{font-size:16px;background:#ffffff07;border-left-color:#e7c37e} .playerCard{border-radius:14px;min-height:360px}.playerBanner{height:220px}.grid10{grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}.profileHero,.legendPanel{scroll-margin-top:95px}.coverPanel{scroll-margin-top:95px}.blindCard,.blindCard.alt{background:linear-gradient(135deg,#273a50,#101b2a);cursor:pointer}.blindCard.selected{outline:3px solid #e7c37e}.revealPhotos{display:grid;grid-template-columns:1fr 1fr;gap:12px}.revealPhoto{display:grid;gap:5px}.revealPhoto img{width:100%;height:150px;object-fit:cover;border-radius:10px}.revealPhoto small{color:#bbc7d7}table td{font-size:16px} .chartLine .head{font-size:17px}.chartLine .bar{height:12px}.legendCard{min-height:280px;border-radius:14px}.legendCard::after{background:linear-gradient(180deg,transparent 25%,#09111cde 100%)}.legendCard[data-legend]{cursor:pointer}.photoCredit{font-size:12px}.clickable:focus-visible,[data-vote]:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #e7c37e}.score{font-size:43px} @media(max-width:800px){header{padding:12px 16px;gap:10px}nav{width:100%;flex-wrap:nowrap;overflow-x:auto;-webkit-overflow-scrolling:touch;scrollbar-width:none;padding-bottom:2px}nav::-webkit-scrollbar{display:none}nav button{white-space:nowrap;flex-shrink:0;padding:8px 11px;font-size:11px}main{padding:16px}.heroContent{padding:25px}.hero p{font-size:18px}.full{display:none}.miniHero{height:185px;margin-bottom:14px}}
.ballotCandidate{font:inherit;text-align:left;color:var(--text);background:linear-gradient(135deg,#1c2b40,#101925);border:2px solid #ffffff20;border-radius:20px;padding:24px;cursor:pointer;min-height:280px}.ballotCandidate.chosen{border-color:var(--gold);background:#293447}.ballotNumber{font-size:clamp(38px,6vw,76px);font-weight:900;color:var(--gold);line-height:1.1}.champion{display:flex;gap:24px;align-items:center;flex-wrap:wrap}.champion img{width: min(400px,100%);max-height:320px;object-fit:cover;border-radius:18px}button:disabled{opacity:.4;cursor:not-allowed}

/* Chatbot Tab Styles */
.chatLayout{display:grid;grid-template-columns:1.35fr .65fr;gap:18px;margin-top:20px}
.chatWindow{display:flex;flex-direction:column;height:560px;padding:0;overflow:hidden}
.chatHeader{padding:16px 20px;border-bottom:1px solid var(--line);background:#0c1420;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.statusBadge{display:inline-flex;align-items:center;gap:8px;font-size:12px;font-weight:700;padding:6px 11px;border-radius:999px;background:#ffffff08;border:1px solid var(--line)}
.statusDot{width:8px;height:8px;border-radius:50%;background:var(--muted)}
.statusDot.online{background:var(--green);box-shadow:0 0 8px var(--green)}
.statusDot.offline{background:var(--red)}
.chatLog{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;background:rgba(8,14,24,.55)}
.msgRow{display:flex;flex-direction:column;max-width:84%}
.msgRow.user{align-self:flex-end;align-items:flex-end}
.msgRow.bot{align-self:flex-start;align-items:flex-start}
.msgMeta{font-size:11px;color:var(--muted);margin-bottom:4px;letter-spacing:.05em;text-transform:uppercase;font-weight:700}
.msgBubble{padding:13px 16px;border-radius:16px;font-size:15px;line-height:1.5;white-space:pre-wrap}
.msgRow.user .msgBubble{background:linear-gradient(180deg,#f1d398,#d6a85f);color:#111824;font-weight:500;border-bottom-right-radius:4px}
.msgRow.bot .msgBubble{background:#152235;border:1px solid var(--line);color:var(--text);border-bottom-left-radius:4px}
.chatComposer{display:flex;gap:10px;padding:14px 16px;border-top:1px solid var(--line);background:#0c1420}
.chatInput{flex:1;background:#0e1724;color:var(--text);border:1px solid #2b3b50;border-radius:12px;padding:12px 14px;font:15px Inter,sans-serif;outline:none}
.chatInput:focus{border-color:var(--gold)}
.promptChips{display:flex;flex-direction:column;gap:10px;margin-top:12px}
.chipBtn{text-align:left;background:#ffffff06;border:1px solid var(--line);color:var(--text);padding:12px 14px;border-radius:12px;font:500 13px/1.4 Inter,sans-serif;cursor:pointer;transition:background .15s,border-color .15s}
.chipBtn:hover{background:#ffffff10;border-color:#e7c37e66}
.endpointInput{width:100%;background:#0e1724;color:var(--text);border:1px solid #2b3b50;border-radius:10px;padding:9px 11px;font:13px monospace;margin-top:6px}
@media(max-width:1000px){.chatLayout{display:block}.chatWindow{height:480px;margin-bottom:16px}}
</style>
</head>
<body>
<header><div class="brand">◈ THE HEISMAN LAB <span style="font-size:11px;opacity:.75">/ V8</span></div><nav id="nav"></nav></header>
<main>
<section id="race" class="active"><div class="hero"><div class="heroContent"><div class="eyebrow">CASE 02 · HEISMAN FORECASTING</div><h1>Greatness.<br><span style="color:var(--gold)">Quantified.</span></h1><p class="lead">Can a machine predict college football’s most prestigious award? Seventeen seasons of data. One prediction.</p></div></div><div class="stats"><div class="card stat"><div class="muted">Historical winner accuracy</div><div class="big">64.7%</div><div>11 of 17 seasons</div></div><div class="card stat"><div class="muted">Training observations</div><div class="big">2,125</div><div>Candidate player-seasons</div></div><div class="card stat"><div class="muted">Model type</div><div class="big">500</div><div>Tree random forest</div></div><div class="card stat"><div class="muted">Featured contenders</div><div class="big">25</div><div>Current-season watchlist</div></div></div><div class="topline"><h3>2026 candidate watchlist</h3><div class="sub">Actual statistics through November 28, 2026 · watchlist, not a refreshed model ranking</div></div><div class="boardWrap card"><table><thead><tr><th>No.</th><th>Player</th><th>Pos</th><th>Team</th><th>Record</th><th>Primary TDs (pass/rush/rec)</th><th>Earlier model score</th></tr></thead><tbody id="board"></tbody></table></div><div class="topline"><h3>Feature cards</h3><div class="sub">Select a contender to explore their season.</div></div><div class="grid10" id="topCards"></div></section>
<section id="players"><div class="eyebrow">TOP 25 CONTENDERS</div><h1>Players</h1><div class="note">25-player watchlist · actual position-specific season production through November 28. Earlier model scores are shown separately where available.</div><div class="grid10" id="playersGrid" style="margin-top:18px"></div><div class="profileHero" style="margin-top:20px"><div id="profileCover" class="coverPanel"></div><div class="card" id="profilePanel"></div></div></section>
<section id="compare"><div class="eyebrow">HEAD-TO-HEAD</div><h1>Compare</h1><div class="split"><div class="card"><div class="muted" style="margin-bottom:8px">Player A</div><select id="leftSel"></select></div><div class="card"><div class="muted" style="margin-bottom:8px">Player B</div><select id="rightSel"></select></div></div><div class="compareCols" style="margin-top:18px"><div id="leftMini"></div><div id="rightMini"></div></div><div class="card" id="compareTable" style="margin-top:18px"></div></section>
<section id="time"><div class="eyebrow">HISTORICAL INSERTION</div><h1>Time Machine</h1><div class="note">Explore historic winners and the challenges of comparing players across eras. Historical profiles only; new model rankings require the trained model.</div><div class="gallery" id="legendGrid" style="margin-top:18px"></div><div class="legendPanel"><div id="legendVisual" class="coverPanel"></div><div id="legendInfo" class="card legendDetail"></div></div></section>
<section id="history"><div class="eyebrow">WHAT MATTERS</div><h1>What wins the Heisman?</h1><div class="stats"><div class="card stat"><div class="muted">QB share of winners</div><div class="big">77.3%</div><div>17 of 22 awards</div></div><div class="card stat"><div class="muted">Average finalist team wins</div><div class="big">11.1</div><div>vs. 6.9 for other candidates</div></div><div class="card stat"><div class="muted">Finalist TD production</div><div class="big">+42%</div><div>32.1 vs. 22.6 touchdowns</div></div></div><div class="row"><div class="span6"><div class="card"><h3 style="margin-top:0">Position distribution</h3><div id="posBars"></div></div></div><div class="span6"><div class="card"><h3 style="margin-top:0">What separates finalists?</h3><div id="finalistBars"></div></div></div><div class="span12"><div class="card"><h3 style="margin-top:0">Model feature importance</h3><div id="importance"></div></div></div></div></section>
<section id="backtest"><div class="eyebrow">VALIDATION</div><h1>Can the model pick a winner?</h1><div class="stats"><div class="card stat"><div class="muted">Random forest</div><div class="big">64.7%</div><div>11 / 17 winners</div></div><div class="card stat"><div class="muted">Simple baseline</div><div class="big">41.2%</div><div>7 / 17 winners</div></div><div class="card stat"><div class="muted">Quarterback winners</div><div class="big">84.6%</div><div>11 / 13 correct</div></div><div class="card stat"><div class="muted">Non-QB winners</div><div class="big">0%</div><div>0 / 4 correct</div></div></div><div class="backtestGrid"><div class="card"><div class="topline" style="margin-top:0"><h3 style="font-size:24px">Season-by-season results</h3><select id="btFilter" style="max-width:180px"><option>All</option><option>Correct</option><option>Misses</option></select></div><div class="boardWrap"><table><thead><tr><th>Year</th><th>Model prediction</th><th>Actual winner</th><th>Result</th></tr></thead><tbody id="backtestRows"></tbody></table></div></div><div class="card missList"><h3 style="margin-top:0">Why the misses matter</h3><div class="miss"><strong>Non-QB blind spot</strong><div class="muted">Missed Mark Ingram, Derrick Henry, DeVonta Smith, Travis Hunter.</div></div><div class="miss"><strong>Candidate-screening issue</strong><div class="muted">Offensive yardage screening naturally suppresses defenders.</div></div><div class="miss"><strong>Narrative isn't in the model</strong><div class="muted">Momentum, signature moments, and voter psychology are still real.</div></div><div class="miss"><strong>Team context matters</strong><div class="muted">Statistics alone do not fully explain human voting behavior.</div></div></div></div></section>
<section id="market"><div class="eyebrow">MARKET CHECK</div><h1>Markets</h1><div class="note">Market snapshot · November 30, 2026 (sources captured at different times). Not live. Compare market expectations with the earlier model forecast.</div><div class="marketGrid" style="margin-top:18px"><div class="card marketCard"><div class="marketTop"><div class="eyebrow">KALSHI</div><h3 style="margin:8px 0 0">Heisman odds market</h3><div class="sub">Snapshot from official market page</div></div><div class="marketBody" id="kalshiBox"></div></div><div class="card marketCard"><div class="marketTop"><div class="eyebrow">POLYMARKET</div><h3 style="margin:8px 0 0">Prediction market</h3><div class="sub">Snapshot from official market page</div></div><div class="marketBody" id="polyBox"></div></div><div class="card marketCard"><div class="eyebrow">FANDUEL</div><h3 style="margin:8px 0 0">Sportsbook odds</h3><div class="sub">Snapshot from FanDuel Research</div></div><div class="marketBody" id="fdBox"></div></div></div></section>
<section id="blind"><div class="eyebrow">2026 · THE CLASS BALLOT</div><h1>You decide.</h1><p class="lead">Forget the names, schools and model scores. Compare the numbers. Crown your own Heisman winner.</p><div class="card" id="voteArena" style="margin-top:22px"></div><div class="card" style="margin-top:18px"><h3>How to vote</h3><p>Ask for a show of hands, then click the majority choice. The winner advances. Identities stay hidden until the final reveal. All 25 candidates are from 2026. QB passing, RB rushing and WR receiving statistics are actual recorded totals through November 28.</p></div></section>
<section id="analyst">
  <div class="eyebrow">LIVE MODEL INTERROGATION · OPENAI FUNCTION CALLING</div>
  <h1>Model Analyst</h1>
  <p class="lead">Query the 500-tree Random Forest directly. Ask for rankings, non-QB lane leaders, or run live "what-if" stat and win-percentage simulations.</p>

  <div class="chatLayout">
    <div class="card chatWindow">
      <div class="chatHeader">
        <div style="display:flex;align-items:center;gap:12px">
          <div class="statusBadge" id="apiStatusBadge"><span class="statusDot" id="apiStatusDot"></span><span id="apiStatusText">Checking API...</span></div>
          <span class="sub">Backed by <code>final_model.joblib</code></span>
        </div>
        <button class="btn" id="chatResetBtn" type="button" style="padding:8px 12px;font-size:12px">New Conversation</button>
      </div>

      <div class="chatLog" id="chatLog">
        <div class="msgRow bot">
          <div class="msgMeta">Heisman Lab AI</div>
          <div class="msgBubble">Welcome to the live Model Analyst. Every question triggers our Python Random Forest tools (<code>get_heisman_leaderboard</code> and <code>simulate_heisman_player</code>) to compute exact predicted vote shares and pool percentiles. Try a prompt on the right or ask your own question below.</div>
        </div>
      </div>

      <form class="chatComposer" id="chatForm">
        <input class="chatInput" id="chatInput" type="text" placeholder="e.g., What happens to Darian Mensah's rank if he throws 42 TDs and goes undefeated?" required />
        <button class="btn gold" id="chatSubmit" type="submit">Ask Model</button>
      </form>
    </div>

    <div style="display:flex;flex-direction:column;gap:16px">
      <div class="card">
        <div class="eyebrow">TRY A SCENARIO</div>
        <h3 style="margin:8px 0 4px;font-size:20px">Sample prompts</h3>
        <div class="sub">Click any question to run a live model query.</div>
        <div class="promptChips" id="promptChips">
          <button type="button" class="chipBtn" data-prompt="Who are the top 5 candidates on the 2026 Heisman leaderboard right now?">1. Show the current top 5 Heisman leaderboard</button>
          <button type="button" class="chipBtn" data-prompt="Who leads the non-QB lane right now, and why does the model undervalue non-QBs?">2. Check the top non-QBs (model blind spot)</button>
          <button type="button" class="chipBtn" data-prompt="What if Devon Dampier finishes with 38 passing TDs and 0 late-season losses? How does his predicted vote share change?">3. Simulate Devon Dampier with 38 passing TDs</button>
          <button type="button" class="chipBtn" data-prompt="What if Drew Mestemaker's team win percentage rises to 0.917 (11-1) with 0 late losses?">4. Test team record impact on Drew Mestemaker</button>
          <button type="button" class="chipBtn" data-prompt="What happens if a candidate's win percentage drops to 0.667—do they pass the historical eligibility floor?">5. Test the historical win-percentage floor</button>
        </div>
      </div>

      <div class="card">
        <div class="eyebrow">BACKEND CONNECTION</div>
        <h3 style="margin:8px 0 4px;font-size:18px">FastAPI Endpoint</h3>
        <div class="sub">Default points to your local Uvicorn server. Swap in your deployed Render/Railway URL when live.</div>
        <input class="endpointInput" id="apiEndpointInput" type="text" value="" placeholder="Same-origin (auto) or http://127.0.0.1:8000" />
        <div style="margin-top:10px;display:flex;gap:8px">
          <button type="button" class="btn" id="recheckApiBtn" style="padding:8px 12px;font-size:12px">Test Connection</button>
        </div>
      </div>
    </div>
  </div>
</section>
<section id="methods"><details class="card" style="margin-bottom:20px"><summary>Load full candidate data (presenter setup)</summary><p>Choose the JSON exported from the final Colab cell. Use only a fresh export of actual totals and model results.</p><input type="file" id="load25" accept=".json,application/json"><p id="loadStatus">25 current watchlist candidates loaded. Import a fresh actual-stat model export to replace the earlier scores.</p></details><div class="eyebrow">MODEL NOTES</div><h1>Methods</h1><div class="methodList"><div class="card"><h4>What the model predicts</h4><p>It predicts a normalized voting score, not a true win probability. That score is then used to rank candidates.</p></div><div class="card"><h4>Training design</h4><p>17 seasons, 2,125 candidate observations, and a 500-tree random forest using 25 features.</p></div><div class="card"><h4>What it gets right</h4><p>It is quite good at identifying quarterback winners and generally strong offensive seasons on winning teams.</p></div><div class="card"><h4>Where it struggles</h4><p>Exceptional non-quarterback seasons, defensive edge cases, and anything driven by narrative or media momentum.</p></div><div class="card"><h4>Why the market tab matters</h4><p>Kalshi, Polymarket, and FanDuel reflect broader information sets than pure box-score statistics, so they help frame what the model misses.</p></div><div class="card"><h4>Interpretation</h4><p>The model estimates voting performance, not a calibrated probability. Market prices incorporate additional information and are not directly comparable to model scores.</p></div></div></section>
<footer><p>Stat sources: <a href="https://cfbstats.com/2026/leader/national/player/split01/category02/sort01.html">Passing</a> · <a href="https://www.cfbstats.com/2026/leader/national/player/situational01/category01/sort07.html">Rushing</a> · <a href="https://www.cfbstats.com/2026/leader/national/player/situational01/category03/sort04.html">Receiving</a>. Missing records and photos are not substituted.</p>Case 02 · The Heisman Lab · CollegeFootballData and Heisman historical records · Saved notebook outputs · Photos linked to original sources. Current statistics: CFBStats, through Nov 28, 2026. Earlier model scores are not current predictions or probabilities.</footer>
</main>
<script>
const players = [{"name": "Devon Dampier", "team": "Utah", "pos": "QB", "record": "12-0", "td": 29, "score": 0.22, "yards": 2928, "ints": 8, "team_id": 254, "headshot": "", "color": "#7a263a", "photo": "https://deweb-519a7.b-cdn.net/post-images/f540c5f6-36d8-41dd-9d81-83daab50846c.jpeg", "source": "https://roundtable.io/sports/ncaa/utah/news/utahs-devon-dampier-ranked-top-big-12-qb-ahead-of-2026-season", "caption": "Utah", "kind": "Passing"}, {"name": "Darian Mensah", "team": "Miami", "pos": "QB", "record": "11-1", "td": 34, "score": 0.151, "yards": 3748, "ints": 4, "team_id": 2390, "headshot": "", "color": "#115740", "photo": "https://tarheeltribune.com/wp-content/uploads/2025/11/darian-mensah-e1763575623817.webp", "source": "https://tarheeltribune.com/2025/11/19/belichick-sees-nfl-level-challenge-in-duke-qb-mensah/", "caption": "Duke, 2025", "kind": "Passing"}, {"name": "Drew Mestemaker", "team": "Oklahoma State", "pos": "QB", "record": "8-4", "td": 34, "score": 0.12, "yards": 3926, "ints": 11, "team_id": 197, "headshot": "", "color": "#e67e22", "photo": "https://twsn.net/.image/NjU6MDAwMDAwMDAwMTIxOTQ0/oklahoma-states-drew-mestemaker-17-looks-to-throw-a-pass-in-the-first-half-of-the-college-football-game-between-the-oklahoma.jpg?ar=16-9&profile=w2560", "source": "https://twsn.net/2026/09/14/2027-nfl-mock-draft-week-2-cfb-drew-mestemaker-top-3", "caption": "Oklahoma State", "kind": "Passing"}, {"name": "Collin Dixon", "team": "Illinois", "pos": "WR", "record": "Not verified", "td": 14, "score": 0.085, "yards": 1175, "ints": null, "team_id": 356, "headshot": "", "color": "#ff5f05", "photo": "https://images.sidearmdev.com/convert?type=webp&url=https%3A%2F%2Fdxbhsrqyrr690.cloudfront.net%2Fsidearm.nextgen.sites%2Ffightingillini.com%2Fimages%2F2025%2F9%2F20%2FDSC06883.JPG", "source": "https://fightingillini.com/news/2025/9/20/football-9-illinois-drops-road-game-at-19-indiana.aspx", "caption": "Illinois, 2025", "kind": "Receiving"}, {"name": "Noah Fifita", "team": "Arizona", "pos": "QB", "record": "9-3", "td": 29, "score": 0.052, "yards": 3705, "ints": 6, "team_id": 12, "headshot": "", "color": "#ab0520", "photo": "https://images2.minutemediacdn.com/image/upload/c_fill%2Cw_1200%2Car_1%3A1%2Cf_auto%2Cq_auto%2Cg_auto/images/ImagnImages/mmsport/201/01k1kg3386sevdtvtq4v.jpg", "source": "https://zonazealots.com/arizona-coaches-detail-noah-fifita-s-experience-at-manning-passing-academy", "caption": "Arizona, 2024", "kind": "Passing"}, {"name": "Marcus Stokes", "team": "Memphis", "pos": "QB", "record": "8-4", "td": 30, "score": 0.035, "yards": 3307, "ints": 9, "team_id": 235, "headshot": "", "color": "#003087", "photo": "https://hermes.media.static.aol.com/media/2026/08/30/74a7bcf8-8178-39d9-9eb1-ba3208efe715/6726d874-47fb-467f-a782-4216daa8aa8b.jpg", "source": "https://www.aol.com/articles/west-florida-transfer-marcus-stokes-004625000.html", "caption": "Memphis practice", "kind": "Passing"}, {"name": "Conner Weigman", "team": "Houston", "pos": "QB", "record": "Not verified", "td": 25, "score": 0.029, "yards": 2552, "ints": 3, "team_id": 248, "headshot": "", "color": "#c8102e", "photo": "https://images2.minutemediacdn.com/image/upload/c_crop%2Cx_0%2Cy_57%2Cw_4274%2Ch_2404/c_fill%2Cw_1440%2Car_1440%3A810%2Cf_auto%2Cq_auto%2Cg_auto/images/ImagnImages/mmsport/houston_cougars_on_si/01kqagwmjg2tpqx6dern.jpg", "source": "https://www.si.com/college/houston/football/conner-weigman-is-one-of-the-top-quarterbacks-in-a-loaded-state-texas", "caption": "Houston", "kind": "Passing"}, {"name": "Nate Sheppard", "team": "Duke", "pos": "RB", "record": "Not verified", "td": 21, "score": 0.028, "yards": 1508, "ints": null, "team_id": 150, "headshot": "", "color": "#003087", "photo": "https://images2.minutemediacdn.com/image/upload/c_fill%2Cw_1200%2Car_1%3A1%2Cf_auto%2Cq_auto%2Cg_auto/images/GettyImages/mmsport/175/01k6x2xr5njsyvhm938e.jpg", "source": "https://balldurham.com/this-duke-rookie-running-back-is-turning-into-one-of-the-biggest-breakout-players-across-the-acc-01k6x2dn0k31", "caption": "Duke", "kind": "Rushing"}, {"name": "Easton Messer", "team": "Florida Atlantic", "pos": "WR", "record": "Not verified", "td": 15, "score": 0.027, "yards": 1112, "ints": null, "team_id": 2226, "headshot": "", "color": "#003366", "photo": "https://images.sidearmdev.com/resize?type=jpeg&url=https%3A%2F%2Fdxbhsrqyrr690.cloudfront.net%2Fsidearm.nextgen.sites%2Ffausports.com%2Fimages%2F2025%2F12%2F12%2FEaston_MesserHERO.jpg&width=1600", "source": "https://fausports.com/news/2025/12/12/football-messer-named-to-hero-sports-group-of-five-all-american-team", "caption": "FAU, 2025", "kind": "Receiving"}, {"name": "Jahiem White", "team": "North Texas", "pos": "RB", "record": "Not verified", "td": 16, "score": 0.025, "yards": 1419, "ints": null, "team_id": 249, "headshot": "", "color": "#00853e", "photo": "https://images.sidearmdev.com/resize?type=jpeg&url=https%3A%2F%2Fdxbhsrqyrr690.cloudfront.net%2Fsidearm.nextgen.sites%2Fmeangreensports.com%2Fimages%2F2026%2F9%2F26%2F260924_ABB_FB_vs_HCU__1-2_KQPBh.jpg&width=1600", "source": "https://meangreensports.com/news/2026/9/26/football-white-scores-four-tds-as-mean-green-rout-huskies", "caption": "North Texas", "kind": "Rushing"}, {"name": "Jeremiah Smith", "team": "Ohio State", "pos": "WR", "yards": 1572, "td": 20, "ints": null, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Receiving"}, {"name": "Aiden Flora", "team": "Iowa State", "pos": "RB", "yards": 1714, "td": 17, "ints": null, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Rushing"}, {"name": "Gunner Stockton", "team": "Georgia", "pos": "QB", "yards": 2623, "td": 26, "ints": 4, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "CJ Carr", "team": "Notre Dame", "pos": "QB", "yards": 2966, "td": 27, "ints": 4, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Gio Lopez", "team": "Wake Forest", "pos": "QB", "yards": 2917, "td": 23, "ints": 1, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Keelon Russell", "team": "Alabama", "pos": "QB", "yards": 2696, "td": 22, "ints": 7, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Arch Manning", "team": "Texas", "pos": "QB", "yards": 2628, "td": 22, "ints": 11, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Bear Bachmeier", "team": "BYU", "pos": "QB", "yards": 2631, "td": 17, "ints": 8, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Kevin Jennings", "team": "SMU", "pos": "QB", "yards": 3514, "td": 28, "ints": 8, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Jayden Maiava", "team": "USC", "pos": "QB", "yards": 3251, "td": 25, "ints": 9, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Sam Leavitt", "team": "LSU", "pos": "QB", "yards": 3250, "td": 21, "ints": 12, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Trinidad Chambliss", "team": "Ole Miss", "pos": "QB", "yards": 3090, "td": 26, "ints": 9, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Austin Simmons", "team": "Missouri", "pos": "QB", "yards": 3078, "td": 28, "ints": 6, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Caden Veltkamp", "team": "Florida Atlantic", "pos": "QB", "yards": 3725, "td": 34, "ints": 7, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}, {"name": "Brad Jackson", "team": "Texas State", "pos": "QB", "yards": 3018, "td": 26, "ints": 7, "record": "Not verified", "score": null, "color": "#25334a", "photo": "", "source": "", "caption": "", "team_id": "", "kind": "Passing"}];
const history = [{"year": 2009, "pred": "Kellen Moore", "actual": "Mark Ingram"}, {"year": 2010, "pred": "Cam Newton", "actual": "Cam Newton"}, {"year": 2011, "pred": "Case Keenum", "actual": "Robert Griffin III"}, {"year": 2012, "pred": "Johnny Manziel", "actual": "Johnny Manziel"}, {"year": 2013, "pred": "Jameis Winston", "actual": "Jameis Winston"}, {"year": 2014, "pred": "Marcus Mariota", "actual": "Marcus Mariota"}, {"year": 2015, "pred": "Deshaun Watson", "actual": "Derrick Henry"}, {"year": 2016, "pred": "Lamar Jackson", "actual": "Lamar Jackson"}, {"year": 2017, "pred": "Baker Mayfield", "actual": "Baker Mayfield"}, {"year": 2018, "pred": "Kyler Murray", "actual": "Kyler Murray"}, {"year": 2019, "pred": "Jalen Hurts", "actual": "Joe Burrow"}, {"year": 2020, "pred": "Mac Jones", "actual": "DeVonta Smith"}, {"year": 2021, "pred": "Bryce Young", "actual": "Bryce Young"}, {"year": 2022, "pred": "Caleb Williams", "actual": "Caleb Williams"}, {"year": 2023, "pred": "Jayden Daniels", "actual": "Jayden Daniels"}, {"year": 2024, "pred": "Dillon Gabriel", "actual": "Travis Hunter"}, {"year": 2025, "pred": "Fernando Mendoza", "actual": "Fernando Mendoza"}];
const legends = [{"name": "Cam Newton", "year": 2010, "team": "Auburn", "pos": "QB", "headline": "The ultimate dual-threat season.", "summary": "4,327 total yards and 50 total touchdowns. In a modern context, this is exactly the kind of season your model should love.", "image": "https://s.yimg.com/os/en/auburn_wire_usa_today_articles_537/619909748dbd58270e18953aa49b9cb0", "source": "https://sports.yahoo.com/watch-relive-cam-newton-historic-162334430.html"}, {"name": "Robert Griffin III", "year": 2011, "team": "Baylor", "pos": "QB", "headline": "Elite efficiency on a non-title team.", "summary": "A great stress test for how much your model weights raw production versus team record.", "image": "", "source": "https://www.heisman.com/heisman-winners/"}, {"name": "Johnny Manziel", "year": 2012, "team": "Texas A&M", "pos": "QB", "headline": "The chaos season.", "summary": "Big-time production, signature moments, and a style that broke the mold for a freshman winner.", "image": "https://images2.minutemediacdn.com/image/upload/c_fill%2Cw_1200%2Car_4%3A3%2Cf_auto%2Cq_auto%2Cg_auto/images/ImagnImages/mmsport/all_aggies/01jxfng4xsdyd1aw6x0w.jpg", "source": "https://www.si.com/college/tamu/football/johnny-manziel-gave-texas-am-aggies-most-memorable-moment-of-this-century"}, {"name": "Derrick Henry", "year": 2015, "team": "Alabama", "pos": "RB", "headline": "A non-QB winner your model misses.", "summary": "One of the most important examples in your project because it highlights the model's quarterback bias.", "image": "https://www.si.com/.image/c_fill%2Cw_1440%2Car_1440%3A810%2Cf_auto%2Cq_auto%2Cg_auto/MTY4MTkzMDkwNjg3MDg0NDE3/derrick-henry-alabama-wins-heismanjpg.jpg", "source": "https://www.si.com/college/2015/12/11/derrick-henry-wins-heisman-trophy-2015-alabama"}, {"name": "Lamar Jackson", "year": 2016, "team": "Louisville", "pos": "QB", "headline": "Pure explosion.", "summary": "A high-upside, high-style season that your random forest should be able to recognize from the rushing component.", "image": "", "source": "https://www.heisman.com/heisman-winners/"}, {"name": "Joe Burrow", "year": 2019, "team": "LSU", "pos": "QB", "headline": "The standard for recent QB seasons.", "summary": "Likely one of the strongest modern benchmark seasons to compare against current candidates.", "image": "https://lsusports.net/imgproxy/tYFFAwjqBOlstfQYHSm5hrcghaFpZFVC06k09Ou6mZU/fit/3840/2160/ce/0/aHR0cHM6Ly9zdG9yYWdlLmdvb2dsZWFwaXMuY29tL2xzdXNwb3J0cy1jb20vMjAxOS8xMS80MjViMTIyMS1idXJyb3cyLmpwZw.png", "source": "https://lsusports.net/news/2019/11/09/football-burrow-edwards-helaire-help-no-1-lsu-end-bama-streaks/"}, {"name": "DeVonta Smith", "year": 2020, "team": "Alabama", "pos": "WR", "headline": "The wide receiver exception.", "summary": "Another perfect case study for how real Heisman voters can break positional expectations.", "image": "https://img.bleacherreport.net/img/images/photos/003/898/621/hi-res-af123fb37c8387e45c99acd16d24b68f_crop_exact.jpg?h=1200&q=75&w=1200", "source": "https://bleacherreport.com/articles/2925609-heisman-trophy-2020-speech-and-highlights-from-devonta-smiths-presentation"}, {"name": "Bryce Young", "year": 2021, "team": "Alabama", "pos": "QB", "headline": "Modern pocket-passer winner.", "summary": "Useful as a cleaner, more standard quarterback archetype for model comparison.", "image": "https://i.abcnewsfe.com/a/bc3ad404-fc5e-4b0d-8e52-b2d00790e99c/young-file-ap-ml-230428_1682683008312_hpEmbed_3x2.jpg", "source": "https://www.goodmorningamerica.com/culture/story/1-nfl-draft-pick-bryce-young-couldnt-situation-98930634"}, {"name": "Jayden Daniels", "year": 2023, "team": "LSU", "pos": "QB", "headline": "Prototype for the current era.", "summary": "Passing and rushing production combined into one monster profile.", "image": "https://s.hdnux.com/photos/01/35/42/05/24519038/5/rawImage.jpg", "source": "https://www.ctinsider.com/sports/article/walter-camp-jayden-daniels-18537151.php"}, {"name": "Travis Hunter", "year": 2024, "team": "Colorado", "pos": "CB/WR", "headline": "The ultimate edge case.", "summary": "The kind of season that exposes the limits of offensive candidate screening and conventional model structure.", "image": "https://a4.espncdn.com/combiner/i?img=%2Fphoto%2F2024%2F1211%2Fr1426792_2_1296x729_16-9.jpg", "source": "https://www.espn.co.uk/nfl/draft2025/story/_/id/42914223/2025-nfl-draft-travis-hunter-colorado-receiver-cornerback-champ-bailey-heisman"}];
const blind = [{"title": "2010 vs 2019", "a": {"name": "Cam Newton", "year": 2010, "pos": "QB", "record": "13-0", "line1": "2,589 pass yards \u00b7 1,409 rush yards", "line2": "49 total TD \u00b7 pre-vote production"}, "b": {"name": "Joe Burrow", "year": 2019, "pos": "QB", "record": "13-0", "line1": "4,715 pass yards \u00b7 368 rush yards", "line2": "55 total TD \u00b7 absurd efficiency"}, "note": "Two all-time QB seasons, but in totally different styles."}, {"title": "2011 vs 2021", "a": {"name": "Robert Griffin III", "year": 2011, "pos": "QB", "record": "9-3", "line1": "4,293 total yards", "line2": "47 total TD \u00b7 lower team-win profile"}, "b": {"name": "Bryce Young", "year": 2021, "pos": "QB", "record": "12-1", "line1": "4,872 total yards", "line2": "47 total TD \u00b7 stronger team context"}, "note": "Do you reward the cleaner team r\u00e9sum\u00e9 or the more disruptive outlier season?"}, {"title": "2012 vs 2014", "a": {"name": "Johnny Manziel", "year": 2012, "pos": "QB", "record": "10-2", "line1": "5,116 total yards", "line2": "47 total TD \u00b7 style points everywhere"}, "b": {"name": "Marcus Mariota", "year": 2014, "pos": "QB", "record": "12-1", "line1": "4,454 total yards", "line2": "57 total TD \u00b7 elite efficiency"}, "note": "Electric chaos versus cleaner dominance."}, {"title": "2015 vs 2016", "a": {"name": "Derrick Henry", "year": 2015, "pos": "RB", "record": "12-1", "line1": "2,219 rush yards", "line2": "28 rush TD \u00b7 workhorse case"}, "b": {"name": "Lamar Jackson", "year": 2016, "pos": "QB", "record": "9-3", "line1": "5,114 total yards", "line2": "51 total TD \u00b7 absurd rushing value"}, "note": "A classic non-QB versus dual-threat QB tension point."}, {"title": "2018 vs 2023", "a": {"name": "Kyler Murray", "year": 2018, "pos": "QB", "record": "12-1", "line1": "4,361 total yards", "line2": "54 total TD \u00b7 ridiculous efficiency"}, "b": {"name": "Jayden Daniels", "year": 2023, "pos": "QB", "record": "9-3", "line1": "4,946 total yards", "line2": "50 total TD \u00b7 huge rushing punch"}, "note": "Similar mold, different team r\u00e9sum\u00e9."}, {"title": "2013 vs 2022", "a": {"name": "Jameis Winston", "year": 2013, "pos": "QB", "record": "13-0", "line1": "4,057 pass yards", "line2": "44 total TD \u00b7 title-team glow"}, "b": {"name": "Caleb Williams", "year": 2022, "pos": "QB", "record": "11-2", "line1": "4,537 total yards", "line2": "52 total TD \u00b7 bigger creation burden"}, "note": "How much does being the best player on the best team matter?"}, {"title": "2020 vs 2024", "a": {"name": "DeVonta Smith", "year": 2020, "pos": "WR", "record": "11-0", "line1": "1,511 receiving yards", "line2": "98 receptions \u00b7 pre-vote production"}, "b": {"name": "Travis Hunter", "year": 2024, "pos": "CB/WR", "record": "9-3", "line1": "1,152 receiving yards + two-way snaps", "line2": "15 receiving TD \u00b7 unique role value"}, "note": "The hardest position-adjustment debate on the whole site."}, {"title": "2009 vs 2017", "a": {"name": "Mark Ingram", "year": 2009, "pos": "RB", "record": "13-0", "line1": "1,658 rush yards", "line2": "20 total TD \u00b7 title contender"}, "b": {"name": "Baker Mayfield", "year": 2017, "pos": "QB", "record": "12-1", "line1": "4,627 total yards", "line2": "46 total TD \u00b7 hyper-efficient QB"}, "note": "Old-school power back case against modern quarterback scaling."}, {"title": "2014 vs 2019", "a": {"name": "Marcus Mariota", "year": 2014, "pos": "QB", "record": "12-1", "line1": "4,454 total yards", "line2": "57 total TD"}, "b": {"name": "Joe Burrow", "year": 2019, "pos": "QB", "record": "13-0", "line1": "5,083 total yards", "line2": "60 total TD"}, "note": "Both clearly Heisman-worthy; picking one is still hard."}, {"title": "2016 vs 2024", "a": {"name": "Lamar Jackson", "year": 2016, "pos": "QB", "record": "9-3", "line1": "5,114 total yards", "line2": "51 total TD"}, "b": {"name": "Travis Hunter", "year": 2024, "pos": "CB/WR", "record": "9-3", "line1": "Two-way impact season", "line2": "WR1 production plus elite defense"}, "note": "This is exactly why dictating a winner across eras and positions gets messy fast."}];
const kalshi = [{"name": "Jeremiah Smith", "val": "94%"}, {"name": "Devon Dampier", "val": "6%"}, {"name": "Conner Weigman", "val": "<1%"}, {"name": "Darian Mensah", "val": "<1%"}];
const poly = [{"name": "Jeremiah Smith", "val": "81%"}, {"name": "Darian Mensah", "val": "2.9%"}, {"name": "Gunner Stockton", "val": "1.1%"}, {"name": "Drew Mestemaker", "val": "1.0%"}];
const fd = [{"name": "Jeremiah Smith", "val": "-2000"}, {"name": "Devon Dampier", "val": "+1600"}, {"name": "Darian Mensah", "val": "+4500"}, {"name": "Gio Lopez", "val": "+10000"}];
const featureImportance = [['Touchdown percentile',14.1],['Total touchdowns',12.9],['Rushing yards',11.1],['Win percentage',10.6],['Passing Y/A',7.0],['Total yards percentile',6.6],['Power conference',5.9],['Total yards',5.6],['Rushing touchdowns',4.3],['Rushing YPC',3.9],['Passing interceptions',3.3],['Passing touchdowns',2.9]];
const sectionBg = ['url(https://images.pexels.com/photos/163452/football-american-ball-runner-163452.jpeg?auto=compress&cs=tinysrgb&w=1200)','url(https://images.pexels.com/photos/2207/field-sport-america-football.jpg?auto=compress&cs=tinysrgb&w=1200)','url(https://images.pexels.com/photos/46798/the-ball-stadion-football-the-pitch-46798.jpeg?auto=compress&cs=tinysrgb&w=1200)','url(https://images.pexels.com/photos/274422/pexels-photo-274422.jpeg?auto=compress&cs=tinysrgb&w=1200)'];
const tabs = [['race','The Race'],['analyst','Model Analyst'],['history','Analytics'],['methods','Methods'],['backtest','Backtesting'],['players','Players'],['compare','Compare'],['time','Time Machine'],['market','Markets'],['blind','Blind Vote']];
const $ = id => document.getElementById(id);
$('nav').innerHTML = tabs.map(([id,label],i)=>`<button data-go="${id}" class="${i===0?'active':''}">${label}</button>`).join('');
function go(id){document.querySelectorAll('section').forEach(s=>s.classList.toggle('active',s.id===id));document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.go===id));if(id==='analyst')checkApiHealth();window.scrollTo({top:0,behavior:'smooth'});} $('nav').onclick = e => {const btn=e.target.closest('button[data-go]'); if(btn) go(btn.dataset.go)};
function teamLogo(id){return `https://a.espncdn.com/i/teamlogos/ncaa/500/${id}.png`;}
function initials(name){return name.split(' ').map(x=>x[0]).slice(0,2).join('');}
function recordWinPct(record){const p=record.split('-').map(Number); return Number.isFinite(p[0]/(p[0]+p[1]))?Math.round((p[0]/(p[0]+p[1]))*100):"N/A";} function cardBg(i){return `url("${players[i].photo}")`;}
function portrait(p){return p.headshot ? `<img src="${p.headshot}" alt="${p.name}" onerror="this.parentElement.innerHTML='<div class=\'initial\'>${initials(p.name)}</div>'">` : `<div class="initial">${initials(p.name)}</div>`;}
function topPlayerCard(p,i){return `<article class="playerCard clickable" data-player="${i}" style="--pc:${p.color};--bgimg:${cardBg(i)}"><div class="playerBanner">${p.photo?`<img src="${p.photo}" alt="${p.name} — ${p.caption}" onerror="this.hidden=true">`:"<span class=muted>Photo unavailable</span>"}</div><div class="playerInner"><div class="rankBadge">#${i+1}</div><img class="logo" src="${teamLogo(p.team_id)}" alt="${p.team} logo" onerror="this.style.display='none'"><div style="margin-top:14px" class="muted">${p.team} · ${p.pos}</div><h3 style="font-size:28px;line-height:1.03;letter-spacing:-.04em;margin:6px 0 8px">${p.name}</h3><div class="meta"><span class="pill">${p.record}</span><span class="pill">${p.td} ${p.kind.toLowerCase()} TD</span></div><div class="score">${(p.score==null?"—":p.score.toFixed(3))}</div><div class="muted">earlier model score</div>${p.source?`<a class="photoCredit" href="${p.source}" target="_blank" rel="noopener">Photo · ${p.caption} ↗</a>`:""}</div></article>`;}
$('topCards').innerHTML = players.map(topPlayerCard).join(''); $('playersGrid').innerHTML = players.map(topPlayerCard).join(''); $('board').innerHTML = players.map((p,i)=>`<tr><td>#${i+1}</td><td><strong>${p.name}</strong></td><td>${p.pos}</td><td>${p.team}</td><td>${p.record}</td><td>${p.td} ${p.kind.toLowerCase()}</td><td class="scoreWrap">${(p.score==null?"—":p.score.toFixed(3))}<div class="bar"><i style="width:${(p.score/players[0].score)*100}%"></i></div></td></tr>`).join('');
function profile(playerIdx){const p=players[playerIdx]; $('profileCover').style.background=`linear-gradient(135deg,${p.color||'#1e2e44'},#0b1320 82%)`; $('profileCover').innerHTML = `<div style="position:absolute;top:20px;right:24px;font-size:84px;font-weight:900;letter-spacing:-.05em;color:#ffffff12;user-select:none;z-index:1">${initials(p.name)}</div>${p.photo?`<img src="${p.photo}" alt="${p.name}" onerror="this.remove()" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 25%;z-index:2">`:''}<div class="coverShade" style="z-index:3"></div><div class="coverText" style="z-index:4"><div class="eyebrow">CANDIDATE PROFILE</div><h2>${p.name}</h2><div class="sub">${p.team} · ${p.pos} · watchlist candidate #${playerIdx+1}</div></div>`; $('profilePanel').innerHTML = `<div class="eyebrow">PLAYER BREAKDOWN</div><h2 style="margin-top:10px">${p.name}</h2><div class="meta"><span class="pill">${p.team}</span><span class="pill">${p.pos}</span><span class="pill">${p.record}</span></div><p class="muted">Actual position-specific season totals through November 28, 2026. Earlier model score is from the original notebook run.</p><div class="profileStats"><div class="profileStat"><div class="muted">Earlier model score</div><div class="v">${(p.score==null?"—":p.score.toFixed(3))}</div></div><div class="profileStat"><div class="muted">${p.kind} touchdowns</div><div class="v">${p.td}</div></div><div class="profileStat"><div class="muted">${p.kind} yards</div><div class="v">${p.yards==null?"Not saved":Math.round(p.yards).toLocaleString()}</div></div><div class="profileStat"><div class="muted">Interceptions</div><div class="v">${p.ints??"—"}</div></div><div class="profileStat"><div class="muted">Team win rate</div><div class="v">${recordWinPct(p.record)==="N/A"?"—":recordWinPct(p.record)+"%"}</div></div><div class="profileStat"><div class="muted">Watchlist number</div><div class="v">#${playerIdx+1}</div></div></div>`;}
profile(0); document.addEventListener('click', e => {if(e.target.closest('a'))return; const c=e.target.closest('[data-player]'); if(c){const i=+c.dataset.player; profile(i); go('players'); $('profileCover').scrollIntoView({behavior:'smooth',block:'start'});}});
$('leftSel').innerHTML = players.map((p,i)=>`<option value="${i}">#${i+1} ${p.name}</option>`).join(''); $('rightSel').innerHTML = players.map((p,i)=>`<option value="${i}">#${i+1} ${p.name}</option>`).join(''); $('rightSel').value = 1;
function mini(p,i){const bg=`linear-gradient(135deg,${p.color||'#1e2e44'},#0b1320 82%)`;const watermark=`<div style="position:absolute;top:14px;right:18px;font-size:56px;font-weight:900;letter-spacing:-.05em;color:#ffffff14;user-select:none;z-index:1">${initials(p.name)}</div>`;const photoLayer=p.photo?`<img src="${p.photo}" alt="${p.name}" onerror="this.remove()" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 25%;z-index:2"><div style="position:absolute;inset:0;background:linear-gradient(180deg,#0000 15%,#08111cf2 85%);z-index:3"></div>`:'';return `<div class="miniHero" style="background:${bg}">${watermark}${photoLayer}<div class="miniInfo" style="z-index:4"><div class="eyebrow">${p.team} · ${p.pos}</div><h2 style="font-size:34px;margin:8px 0 6px">${p.name}</h2><div class="meta"><span class="pill">Record ${p.record}</span><span class="pill">Score ${(p.score==null?"—":p.score.toFixed(3))}</span></div></div></div>`;}
function compare(){const a=players[+$('leftSel').value], b=players[+$('rightSel').value], ai=+$('leftSel').value, bi=+$('rightSel').value; $('leftMini').innerHTML=mini(a,ai); $('rightMini').innerHTML=mini(b,bi); const rows=[['Earlier model score',(a.score==null?"—":a.score.toFixed(3)),(b.score==null?"—":b.score.toFixed(3)),a.score,b.score],['Primary touchdowns ('+a.kind+' / '+b.kind+')',a.td,b.td,a.td,b.td],['Primary yards ('+a.kind+' / '+b.kind+')',a.yards==null?"Not saved":Math.round(a.yards).toLocaleString(),b.yards==null?"Not saved":Math.round(b.yards).toLocaleString(),a.yards,b.yards],['Interceptions',a.ints,b.ints,a.ints??0,b.ints??0],['Team record',a.record,b.record,0,0]]; $('compareTable').innerHTML = `<h3 style="margin-top:0">Statistical matchup</h3>` + rows.map(r=>`<div class="duelRow"><strong>${r[0]}</strong><div class="duelPair"><div class="cell"><div>${r[1]}</div><div class="bar"><i style="width:${100*(r[3]??0)/Math.max(r[3]??0,r[4]??0,.001)}%"></i></div></div><div class="cell"><div>${r[2]}</div><div class="bar"><i style="width:${100*(r[4]??0)/Math.max(r[3]??0,r[4]??0,.001)}%"></i></div></div></div></div>`).join('');}
$('leftSel').onchange = compare; $('rightSel').onchange = compare; compare();
function renderBars(target, data){$(target).innerHTML = data.map(([name,val,max])=>`<div class="chartLine"><div class="head"><strong>${name}</strong><span>${val}</span></div><div class="bar"><i style="width:${100*val/max}%"></i></div></div>`).join('');}
renderBars('posBars', [['QB winners',17,22],['RB winners',3,22],['WR winners',1,22],['Defensive winners',0,22],['CB/WR winners',1,22]]); renderBars('finalistBars', [['Avg team wins (finalists)',11.1,12],['Avg total TD (finalists)',32.1,40],['Avg total yards (finalists)',3137,3500],['Avg rushing yards (finalists)',652,800]]); renderBars('importance', featureImportance.map(x=>[x[0],x[1],15]));
function renderBacktest(){const filter=$('btFilter').value; $('backtestRows').innerHTML = history.filter(r=>filter==='All'||(filter==='Correct'?r.pred===r.actual:r.pred!==r.actual)).map(r=>`<tr><td>${r.year}</td><td>${r.pred}</td><td>${r.actual}</td><td style="color:${r.pred===r.actual?'var(--green)':'var(--red)'};font-weight:800">${r.pred===r.actual?'Correct':'Miss'}</td></tr>`).join('');} $('btFilter').onchange = renderBacktest; renderBacktest();
$('legendGrid').innerHTML = legends.map((l,i)=>`<article class="legendCard clickable" data-legend="${i}" style="--bgimg:${l.image?`url('${l.image}')`:'linear-gradient(135deg,#35445a,#111b29)'}"><div class="copy"><div class="eyebrow">${l.year}</div><h3 style="font-size:30px;line-height:1.02;letter-spacing:-.05em;margin:8px 0 6px">${l.name}</h3><div class="meta"><span class="pill">${l.team}</span><span class="pill">${l.pos}</span></div></div></article>`).join('');
function showLegend(i){const l=legends[i]; $('legendVisual').style.setProperty('--cover',l.image?`url('${l.image}')`:'linear-gradient(135deg,#35445a,#111b29)'); $('legendVisual').innerHTML = `<div class="coverShade"></div><div class="coverText"><div class="eyebrow">${l.year} TIME MACHINE PICK</div><h2>${l.name}</h2><div class="sub">${l.team} · ${l.pos} · <a href="${l.source}" target="_blank" rel="noopener">Photo / archive</a></div></div>`; $('legendInfo').innerHTML = `<div class="eyebrow">WHY THIS SEASON MATTERS</div><h2 style="margin-top:10px">${l.headline}</h2><p>${l.summary}</p><div class="profileStats"><div class="profileStat"><div class="muted">Season</div><div class="v">${l.year}</div></div><div class="profileStat"><div class="muted">Player type</div><div class="v">${l.pos}</div></div></div><div class="note" style="margin-top:16px">Historical profile · not a simulated 2026 ranking.</div>`;}
showLegend(0); document.addEventListener('click', e=>{const el=e.target.closest('[data-legend]'); if(el){showLegend(+el.dataset.legend);$('legendVisual').scrollIntoView({behavior:'smooth',block:'start'})}});
function marketBox(target, rows, href, label){$(target).innerHTML = rows.map(r=>`<div class="line"><strong>${r.name}</strong><span>${r.val}</span></div>`).join('') + `<a class="srcBtn" href="${href}" target="_blank" rel="noopener">Open ${label} source ↗</a>`;} marketBox('kalshiBox',kalshi,'https://kalshi.com/college-football/heisman-odds','Kalshi'); marketBox('polyBox',poly,'https://polymarket.com/event/ncaa-football-2026-heisman-award-winner-20260731185656435?marketSlug=will-kevin-jennings-win-the-2026-heisman-trophy-20260731185756319&outcomeIndex=1','Polymarket'); marketBox('fdBox',fd,'https://www.fanduel.com/research/heisman-odds-update-jeremiah-smith-has-taken-over','FanDuel');
document.addEventListener('keydown',e=>{if(['Enter',' '].includes(e.key)&&e.target.matches('[data-player],[data-legend]')){e.preventDefault();e.target.click()}});
document.querySelectorAll('[data-player],[data-legend]').forEach(x=>{x.tabIndex=0;x.setAttribute('role','button')});
$('board').querySelectorAll('tr').forEach((r,i)=>{r.tabIndex=0;r.setAttribute('role','button');r.dataset.player=i;r.style.cursor='pointer'});
// Optional browser fullscreen, without a separate presentation mode.
const fs=document.createElement('button');fs.textContent='⛶ Full screen';fs.className='full';fs.onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen?.().catch(()=>{})};document.querySelector('header').append(fs);

const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const originalPhotos=new Map(players.map(p=>[p.name,p]));
const countNote=document.createElement('p');countNote.className='sub';countNote.id='countNote';$('board').closest('table').before(countNote);
function redrawCandidates(){
 countNote.textContent=`${players.length} candidates · actual season statistics · earlier model scores where available`;
 $('topCards').innerHTML=players.slice(0,3).map(topPlayerCard).join('');$('playersGrid').innerHTML=players.map(topPlayerCard).join('');
 $('board').innerHTML=players.map((p,i)=>`<tr tabindex="0" role="button" data-player="${i}" style="cursor:pointer"><td>#${i+1}</td><td><strong>${esc(p.name)}</strong></td><td>${esc(p.pos)}</td><td>${esc(p.team)}</td><td>${esc(p.record)}</td><td>${p.td} ${p.kind.toLowerCase()}</td><td>${(p.score==null?"—":p.score.toFixed(3))}</td></tr>`).join('');
 for(const id of ['leftSel','rightSel'])$(id).innerHTML=players.map((p,i)=>`<option value="${i}">#${i+1} ${esc(p.name)}</option>`).join('');$('rightSel').value=1;profile(0);compare();document.querySelectorAll('[data-player]').forEach(x=>{x.tabIndex=0;x.setAttribute('role','button')});resetBallot();
}
$('load25').onchange=async e=>{try{const file=e.target.files[0];if(!file)return;const rows=JSON.parse(await file.text());if(!Array.isArray(rows)||rows.length<25)throw Error('Need at least 25 exported rows');const parsed=rows.slice(0,25).map(r=>{for(const k of ['player','position','team','team_wins','team_losses','total_TD','total_yards','passing_INT','predicted_vote_share'])if(r[k]==null)throw Error('Missing '+k);if(![r.team_wins,r.team_losses,r.total_TD,r.total_yards,r.passing_INT].every(Number.isInteger)||!Number.isFinite(r.predicted_vote_share))throw Error('Invalid numeric data');let old=originalPhotos.get(r.player)||{};return {...old,name:esc(r.player),team:esc(r.team),pos:esc(r.position),record:`${r.team_wins}-${r.team_losses}`,kind:"Total offensive",td:r.total_TD,yards:r.total_yards,ints:r.passing_INT,score:r.predicted_vote_share,color:old.color||'#25334a',photo:old.photo||'',source:old.source||'',caption:old.caption||'Photo unavailable',team_id:old.team_id||''};});parsed.sort((a,b)=>b.score-a.score);players.splice(0,players.length,...parsed);redrawCandidates();$('loadStatus').textContent='25 actual model rows loaded successfully. Missing photos are not substituted.';}catch(err){$('loadStatus').textContent=err.message;}};
let contestants=[],nextRound=[],match=0,round=1,played=0,selected=null,finished=false;
function resetBallot(){contestants=players.map((p,i)=>({p,i})); // fixed interleaving avoids exposing model ranks
 contestants=contestants.filter((_,i)=>i%2===0).concat(contestants.filter((_,i)=>i%2===1).reverse());nextRound=[];match=0;round=1;played=0;selected=null;finished=false;renderBallot();}
function anonymousCard(c,side){let p=c.p;return `<button class="ballotCandidate ${selected===side?'chosen':''}" data-ballot="${side}"><div class="eyebrow">CANDIDATE ${side.toUpperCase()} · ${p.pos}</div><div class="ballotNumber">${p.td}</div><div class="muted">${p.kind} touchdowns</div><div class="profileStats"><div class="profileStat"><div class="muted">${p.kind} yards</div><div class="v">${p.yards==null?'N/A':Math.round(p.yards).toLocaleString()}</div></div><div class="profileStat"><div class="muted">Team record</div><div class="v">${p.record}</div></div></div><p>${p.pos==='QB'?'Passing interceptions: '+p.ints:''}</p><strong>Vote ${side.toUpperCase()}</strong></button>`;}
function renderBallot(){let el=$('voteArena');if(contestants.length===1){finished=true;let c=contestants[0],p=c.p;el.innerHTML=`<div class="eyebrow">THE CLASS HAS SPOKEN</div><div class="champion">${p.photo?`<img src="${p.photo}" alt="${p.name}" onerror="this.hidden=true">`:''}<div><h2>${p.name}</h2><p>${p.team} · ${p.pos}</p><div class="ballotNumber">CLASS WINNER</div><p>Earlier model score: ${p.score==null?"Not available":p.score.toFixed(3)} · Earlier model favorite: Devon Dampier</p><button class="btn gold" id="resetBallot">New ballot</button></div></div>`;$('resetBallot').onclick=resetBallot;return;}
 if(match+1>=contestants.length){if(match<contestants.length)nextRound.push(contestants[match]);contestants=nextRound;nextRound=[];match=0;round++;renderBallot();return;}
 el.innerHTML=`<div class="topline"><h3>${contestants.length===2?'The final':'Round '+round}</h3><div class="sub">Vote ${played+1} of ${players.length-1} · ${players.length} candidates</div></div><div class="bar"><i style="width:${100*played/(players.length-1)}%"></i></div><div class="blindPair" style="margin-top:20px">${anonymousCard(contestants[match],'a')}${anonymousCard(contestants[match+1],'b')}</div><div class="blindActions"><button class="btn" id="resetBallot">Restart</button><button class="btn gold" id="confirmBallot" ${selected?'':'disabled'}>${contestants.length===2?'Crown our Heisman':'Confirm class vote →'}</button></div>`;el.querySelectorAll('[data-ballot]').forEach(b=>b.onclick=()=>{selected=b.dataset.ballot;renderBallot()});$('resetBallot').onclick=resetBallot;$('confirmBallot').onclick=()=>{if(!selected)return;nextRound.push(contestants[match+(selected==='b'?1:0)]);match+=2;played++;selected=null;renderBallot()};}
redrawCandidates();

// --- Model Analyst Chatbot Logic ---
let previousResponseId = null;
function getApiBase(){const v=($('apiEndpointInput').value||'').trim().replace(/\/+$/,'');if(v)return v;return window.location.protocol.startsWith('http')?window.location.origin:'http://127.0.0.1:8000';}
async function checkApiHealth(){
  const dot=$('apiStatusDot'), txt=$('apiStatusText');
  dot.className='statusDot'; txt.textContent='Checking API...';
  try{
    const res=await fetch(`${getApiBase()}/api/health`);
    if(!res.ok)throw Error();
    const data=await res.json();
    dot.className='statusDot online';
    txt.textContent=`Model Online · Floor ${data.win_pct_floor}`;
  }catch(_){
    dot.className='statusDot offline';
    txt.textContent='Backend Offline';
  }
}
function appendChatMessage(text, role){
  const row=document.createElement('div');
  row.className=`msgRow ${role}`;
  const meta=document.createElement('div');
  meta.className='msgMeta';
  meta.textContent=role==='user'?'You':'Heisman Lab AI';
  const bubble=document.createElement('div');
  bubble.className='msgBubble';
  bubble.textContent=text;
  row.append(meta, bubble);
  $('chatLog').append(row);
  $('chatLog').scrollTop=$('chatLog').scrollHeight;
  return bubble;
}
async function sendChatMessage(text){
  const msg=text.trim();
  if(!msg)return;
  appendChatMessage(msg,'user');
  $('chatInput').value='';
  $('chatInput').disabled=true;
  $('chatSubmit').disabled=true;
  const botBubble=appendChatMessage('Querying 500-tree Random Forest...','bot');
  try{
    const res=await fetch(`${getApiBase()}/api/chat`,{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:msg,previous_response_id:previousResponseId})
    });
    if(!res.ok){
      const errBody=await res.text();
      throw Error(`HTTP ${res.status}: ${errBody}`);
    }
    const data=await res.json();
    previousResponseId=data.response_id;
    botBubble.textContent=data.reply;
  }catch(err){
    botBubble.textContent=`Could not reach the FastAPI model backend at ${getApiBase()}/api/chat.\n\nMake sure uvicorn is running (uvicorn app:app --reload) and ALLOWED_ORIGINS includes your frontend origin.`;
    console.error(err);
  }finally{
    $('chatInput').disabled=false;
    $('chatSubmit').disabled=false;
    $('chatInput').focus();
  }
}
$('chatForm').onsubmit=e=>{e.preventDefault();sendChatMessage($('chatInput').value);};
$('chatResetBtn').onclick=()=>{
  previousResponseId=null;
  $('chatLog').innerHTML='';
  appendChatMessage('Conversation reset. Ask a new question about the 2026 Heisman race or simulate a player scenario.','bot');
};
$('recheckApiBtn').onclick=checkApiHealth;
$('promptChips').onclick=e=>{
  const chip=e.target.closest('[data-prompt]');
  if(chip && !$('chatInput').disabled)sendChatMessage(chip.dataset.prompt);
};

// Auto-sync players list with live backend /api/watchlist so Compare, Players, and Race tabs show real records & scores
async function syncLiveWatchlist(){
  try{
    const res = await fetch(`${getApiBase()}/api/watchlist`);
    if(!res.ok) return;
    const data = await res.json();
    if(!data.players || !data.players.length) return;
    const liveMap = new Map(data.players.map(x => [x.player.toLowerCase(), x]));
    for(const p of players){
      const match = liveMap.get(p.name.toLowerCase());
      if(match){
        p.record = match.record;
        p.score = match.score;
        p.td = match.td;
        p.yards = match.yards;
        if(match.ints !== null) p.ints = match.ints;
        p.kind = "Total offensive";
      }
    }
    players.sort((a,b) => (b.score ?? -1) - (a.score ?? -1));
    redrawCandidates();
    const statusEl = $('loadStatus');
    if(statusEl) statusEl.textContent = 'Synced live records and Random Forest scores from backend model.';
  }catch(_){}
}
syncLiveWatchlist();

</script>
</body></html>
