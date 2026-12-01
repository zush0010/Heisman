import json
import os
import urllib.parse
import urllib.request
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


# --- ESPN Headshot & Team Metadata Cache ---
MEDIA_CACHE_PATH = "data/player_media_cache.json"
TEAM_COLORS = {
    "Utah": "#7a263a", "Miami": "#115740", "Oklahoma State": "#e67e22",
    "Illinois": "#ff5f05", "Arizona": "#ab0520", "Memphis": "#003087",
    "Houston": "#c8102e", "Duke": "#003087", "Florida Atlantic": "#003366",
    "North Texas": "#00853e", "Ohio State": "#bb0000", "Iowa State": "#c8102e",
    "Georgia": "#ba0c2f", "Notre Dame": "#0c2340", "Wake Forest": "#9e7e38",
    "Alabama": "#9e1b32", "Texas": "#bf5700", "BYU": "#002e5d",
    "SMU": "#354ca1", "USC": "#990000", "LSU": "#461d7c",
    "Ole Miss": "#14213d", "Missouri": "#f1b82d", "Texas State": "#501214",
    "Tennessee": "#ff8200", "Oregon": "#154733", "Penn State": "#041e42",
    "Michigan": "#00274c", "Clemson": "#f56600", "Florida State": "#782f40",
}


def _lookup_espn_player(player_name: str, team_name: str) -> dict:
    try:
        q = urllib.parse.quote(player_name)
        url = f"https://site.web.api.espn.com/apis/common/v3/search?query={q}&limit=6&type=player"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        candidates = [
            item for item in payload.get("items", [])
            if item.get("league") == "college-football"
        ]
        # Prefer matching team name if multiple athletes share the same name
        chosen = None
        for item in candidates:
            rel_team = item.get("teamRelationships", [{}])[0].get("core", {}).get("displayName", "")
            if team_name.lower() in rel_team.lower() or rel_team.lower() in team_name.lower():
                chosen = item
                break
        if not chosen and candidates:
            chosen = candidates[0]

        if chosen:
            athlete_id = str(chosen.get("id", ""))
            core_team = chosen.get("teamRelationships", [{}])[0].get("core", {})
            team_id = str(core_team.get("id", ""))
            raw_color = str(core_team.get("color", "")).strip()
            hex_color = f"#{raw_color}" if raw_color and len(raw_color) == 6 else TEAM_COLORS.get(team_name, "#25334a")
            return {
                "headshot": f"https://a.espncdn.com/i/headshots/college-football/players/full/{athlete_id}.png" if athlete_id else "",
                "team_id": team_id,
                "color": hex_color,
            }
    except Exception:
        pass
    return {"headshot": "", "team_id": "", "color": TEAM_COLORS.get(team_name, "#25334a")}


def build_player_media_cache() -> dict:
    cache = {}
    if os.path.exists(MEDIA_CACHE_PATH):
        try:
            with open(MEDIA_CACHE_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    updated = False
    for _, row in pool_df.iterrows():
        name = str(row["player"]).strip()
        team = str(row["team"]).strip()
        if name not in cache:
            cache[name] = _lookup_espn_player(name, team)
            updated = True

    if updated:
        try:
            with open(MEDIA_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2)
        except Exception:
            pass
    return cache


PLAYER_MEDIA = build_player_media_cache()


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
    board_lookup = {}
    if "player" in board_df.columns:
        for _, r in board_df.iterrows():
            board_lookup[str(r["player"]).strip().lower()] = r.to_dict()

    rows = []
    for _, r in sim.iterrows():
        name = str(r["player"]).strip()
        team = str(r["team"]).strip()
        b = board_lookup.get(name.lower(), {})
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
        media = PLAYER_MEDIA.get(name, {})

        rows.append({
            "player": name,
            "team": team,
            "position": str(r["position"]),
            "record": rec,
            "td": int(round(float(td_val))) if pd.notna(td_val) else 0,
            "yards": int(round(float(yds_val))) if pd.notna(yds_val) else 0,
            "ints": int(round(float(int_val))) if pd.notna(int_val) and str(r["position"]) == "QB" else None,
            "score": round(float(score_val), 4) if pd.notna(score_val) else 0.0,
            "headshot": media.get("headshot", ""),
            "team_id": media.get("team_id", ""),
            "color": media.get("color", TEAM_COLORS.get(team, "#25334a")),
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
