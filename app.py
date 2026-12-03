import json
import os
import re
import time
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
    f"(Random Forest trained on 2009-2025 seasons; LOSO accuracy: {LOSO_WINNERS}/{LOSO_OF} winners). "
    "The model outputs 'predicted_vote_share' (0.0 to 1.0 scale, where 1.0 equals the season's top vote-getter) "
    f"and enforces a historical team win_pct floor of {WIN_PCT_FLOOR}. "
    "Always call get_heisman_leaderboard, simulate_heisman_player, or get_market_vs_model_comparison before answering "
    "questions about rankings, Polymarket odds, hybrid blended scores, or what-if scenarios. "
    "Note when relevant that non-QBs are historically undervalued by raw vote-share models (use position_filter='NON-QB' for the non-QB lane). "
    "Format responses cleanly using Markdown: use **bold** for player names and key metrics, "
    "and use a compact Markdown table when presenting leaderboards or comparing multiple candidates."
)


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# --- Live Polymarket Gamma API Fetcher ---
POLYMARKET_EVENT_SLUG = os.getenv(
    "POLYMARKET_EVENT_SLUG",
    "ncaa-football-2026-heisman-award-winner-20260731185656435",
)
POLY_CACHE_TTL = 900  # 15 minutes
_poly_cache = {"ts": 0.0, "probs": {}, "live": False, "updated_at": "Snapshot"}

FALLBACK_POLY_PROBS = {
    _norm_name("Jeremiah Smith"): 0.81,
    _norm_name("Devon Dampier"): 0.06,
    _norm_name("Darian Mensah"): 0.029,
    _norm_name("Gunner Stockton"): 0.011,
    _norm_name("Drew Mestemaker"): 0.010,
    _norm_name("Conner Weigman"): 0.008,
    _norm_name("Gio Lopez"): 0.008,
    _norm_name("CJ Carr"): 0.007,
    _norm_name("Arch Manning"): 0.006,
    _norm_name("Noah Fifita"): 0.005,
}


def fetch_polymarket_probs() -> dict:
    now = time.time()
    if _poly_cache["probs"] and (now - _poly_cache["ts"]) < POLY_CACHE_TTL:
        return _poly_cache

    probs = dict(FALLBACK_POLY_PROBS)
    live_ok = False
    try:
        url = f"https://gamma-api.polymarket.com/events/slug/{POLYMARKET_EVENT_SLUG}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            event_data = json.loads(resp.read().decode("utf-8"))

        parsed = {}
        for m in event_data.get("markets", []):
            if m.get("closed"):
                continue
            q = str(m.get("question") or m.get("groupItemTitle") or "")
            raw_prices = m.get("outcomePrices", "[]")
            prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
            if not prices:
                continue
            best_bid = m.get("bestBid")
            best_ask = m.get("bestAsk")
            if best_bid is not None and best_ask is not None and (float(best_bid) + float(best_ask)) > 0:
                yes_prob = (float(best_bid) + float(best_ask)) / 2.0
            else:
                yes_prob = float(prices[0])
            cand_name = str(m.get("groupItemTitle") or "").strip()
            if not cand_name:
                match = re.search(r"Will\s+(.+?)\s+win\b", q, re.IGNORECASE)
                if match:
                    cand_name = match.group(1).strip()
            if cand_name:
                parsed[_norm_name(cand_name)] = round(yes_prob, 4)

        if parsed:
            probs = parsed
            live_ok = True
    except Exception:
        pass

    _poly_cache["ts"] = now
    _poly_cache["probs"] = probs
    _poly_cache["live"] = live_ok
    _poly_cache["updated_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now)) if live_ok else "Fallback Snapshot"
    return _poly_cache


# --- ESPN Team Roster & Headshot Resolver ---
MEDIA_CACHE_PATH = "data/player_media_cache.json"

ESPN_TEAMS = {
    "utah": ("254", "#7a263a"),
    "miami": ("2390", "#115740"),
    "oklahoma state": ("197", "#e67e22"),
    "illinois": ("356", "#ff5f05"),
    "arizona": ("12", "#ab0520"),
    "memphis": ("235", "#003087"),
    "houston": ("248", "#c8102e"),
    "duke": ("150", "#003087"),
    "florida atlantic": ("2226", "#003366"),
    "north texas": ("249", "#00853e"),
    "ohio state": ("194", "#bb0000"),
    "iowa state": ("66", "#c8102e"),
    "georgia": ("61", "#ba0c2f"),
    "notre dame": ("87", "#0c2340"),
    "wake forest": ("154", "#9e7e38"),
    "alabama": ("333", "#9e1b32"),
    "texas": ("251", "#bf5700"),
    "byu": ("252", "#002e5d"),
    "smu": ("2567", "#354ca1"),
    "usc": ("30", "#990000"),
    "lsu": ("99", "#461d7c"),
    "ole miss": ("145", "#14213d"),
    "missouri": ("142", "#f1b82d"),
    "texas state": ("326", "#501214"),
    "tennessee": ("2633", "#ff8200"),
    "oregon": ("2483", "#154733"),
    "penn state": ("213", "#041e42"),
    "michigan": ("130", "#00274c"),
    "clemson": ("228", "#f56600"),
    "florida state": ("52", "#782f40"),
    "indiana": ("84", "#990000"),
    "texas a&m": ("245", "#500000"),
    "south carolina": ("2579", "#73000a"),
    "kansas state": ("2306", "#512888"),
    "colorado": ("38", "#cfb87c"),
    "boise state": ("68", "#0033a0"),
    "vanderbilt": ("238", "#866d4b"),
    "louisville": ("97", "#ad0000"),
    "georgia tech": ("59", "#b3a369"),
    "virginia": ("258", "#232d4b"),
    "california": ("25", "#003262"),
    "stanford": ("24", "#8c1515"),
    "ucla": ("26", "#2d68c4"),
    "washington": ("264", "#4b2e83"),
    "florida": ("57", "#0021a5"),
    "auburn": ("2", "#0c2340"),
    "arkansas": ("8", "#9d2235"),
    "kentucky": ("96", "#0033a0"),
    "mississippi state": ("344", "#660000"),
    "oklahoma": ("201", "#841617"),
    "tcu": ("2628", "#4d1979"),
    "baylor": ("239", "#154734"),
    "texas tech": ("2641", "#cc0000"),
    "west virginia": ("277", "#002855"),
    "kansas": ("2305", "#0051ba"),
    "cincinnati": ("2132", "#e00122"),
    "ucf": ("2116", "#ba9b37"),
    "nebraska": ("158", "#e41c38"),
    "iowa": ("2294", "#ffcd00"),
    "wisconsin": ("275", "#c5050c"),
    "minnesota": ("135", "#7a0019"),
    "northwestern": ("77", "#4e2a84"),
    "purdue": ("2509", "#ceb888"),
    "michigan state": ("127", "#18453b"),
    "maryland": ("120", "#e03a3e"),
    "rutgers": ("164", "#cc0033"),
    "pittsburgh": ("221", "#003594"),
    "syracuse": ("183", "#f76900"),
    "boston college": ("103", "#98002e"),
    "nc state": ("152", "#cc0000"),
    "north carolina": ("153", "#7bafd4"),
    "virginia tech": ("259", "#630031"),
    "tulane": ("2655", "#006747"),
    "unlv": ("2439", "#cf0a2c"),
    "fresno state": ("278", "#db0032"),
    "san jose state": ("23", "#0055a2"),
    "army": ("349", "#d4bf91"),
    "navy": ("2426", "#00205b"),
}


def _fetch_espn_roster(team_id: str) -> dict:
    roster_map = {}
    if not team_id:
        return roster_map
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/football/college-football/teams/{team_id}/roster"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        for group in data.get("athletes", []):
            items = group.get("items", []) if isinstance(group, dict) else []
            for ath in items:
                full_name = ath.get("fullName") or ath.get("displayName") or ""
                aid = str(ath.get("id", ""))
                hs = ath.get("headshot", {}).get("href") if isinstance(ath.get("headshot"), dict) else ""
                if not hs and aid:
                    hs = f"https://a.espncdn.com/i/headshots/college-football/players/full/{aid}.png"
                if full_name and hs:
                    roster_map[_norm_name(full_name)] = hs
    except Exception:
        pass
    return roster_map


def build_player_media_cache() -> dict:
    cache = {}
    if os.path.exists(MEDIA_CACHE_PATH):
        try:
            with open(MEDIA_CACHE_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    teams_needed = {}
    for _, row in pool_df.iterrows():
        name = str(row["player"]).strip()
        team = str(row["team"]).strip()
        cached = cache.get(name, {})
        if not cached.get("headshot"):
            teams_needed.setdefault(team, []).append(name)

    updated = False
    for team, names in teams_needed.items():
        tid, color = ESPN_TEAMS.get(team.lower(), ("", "#25334a"))
        roster_map = _fetch_espn_roster(tid)
        for name in names:
            hs = roster_map.get(_norm_name(name), "")
            cache[name] = {"headshot": hs, "team_id": tid, "color": color}
            updated = True

    if updated:
        try:
            with open(MEDIA_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2)
        except Exception:
            pass
    return cache


PLAYER_MEDIA = build_player_media_cache()


# --- Shared Watchlist + Polymarket Builder ---
def build_combined_watchlist() -> tuple[list[dict], dict]:
    poly_state = fetch_polymarket_probs()
    poly_probs = poly_state["probs"]

    sim = pool_df.copy()
    sim["live_score"] = model.predict(sim[FINAL_FEATURES])
    board_lookup = {}
    if "player" in board_df.columns:
        for _, r in board_df.iterrows():
            board_lookup[_norm_name(r["player"])] = r.to_dict()

    rows = []
    for _, r in sim.iterrows():
        name = str(r["player"]).strip()
        norm = _norm_name(name)
        team = str(r["team"]).strip()
        b = board_lookup.get(norm, {})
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
        tid_default, color_default = ESPN_TEAMS.get(team.lower(), ("", "#25334a"))
        media = PLAYER_MEDIA.get(name, {})

        rows.append({
            "player": name,
            "norm": norm,
            "team": team,
            "position": str(r["position"]),
            "record": rec,
            "td": int(round(float(td_val))) if pd.notna(td_val) else 0,
            "yards": int(round(float(yds_val))) if pd.notna(yds_val) else 0,
            "ints": int(round(float(int_val))) if pd.notna(int_val) and str(r["position"]) == "QB" else None,
            "score": round(float(score_val), 4) if pd.notna(score_val) else 0.0,
            "market_prob": round(float(poly_probs.get(norm, 0.0)), 4),
            "headshot": media.get("headshot", ""),
            "team_id": media.get("team_id") or tid_default,
            "color": media.get("color") or color_default,
        })

    total_score = sum(x["score"] for x in rows) or 1.0
    for x in rows:
        x["model_share"] = round(x["score"] / total_score, 4)

    rows.sort(key=lambda x: x["score"], reverse=True)
    for idx, x in enumerate(rows):
        x["model_rank"] = idx + 1

    return rows, poly_state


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


def get_market_vs_model_comparison(market_weight: float = 0.35, top_n: int = 8) -> dict:
    w = max(0.0, min(1.0, float(market_weight)))
    rows, poly_state = build_combined_watchlist()

    for x in rows:
        x["blended_score"] = round((1.0 - w) * x["model_share"] + w * x["market_prob"], 4)
        x["market_minus_model"] = round(x["market_prob"] - x["model_share"], 4)

    blended_sorted = sorted(rows, key=lambda x: x["blended_score"], reverse=True)
    for idx, x in enumerate(blended_sorted):
        x["blended_rank"] = idx + 1

    top_blended = blended_sorted[:top_n]
    seen = {x["norm"] for x in top_blended}
    for x in sorted(rows, key=lambda r: r["market_prob"], reverse=True)[:4]:
        if x["norm"] not in seen and x["market_prob"] > 0:
            top_blended.append(x)
            seen.add(x["norm"])

    return {
        "market_weight": round(w, 2),
        "stats_model_weight": round(1.0 - w, 2),
        "polymarket_live": poly_state["live"],
        "polymarket_updated_at": poly_state["updated_at"],
        "candidates": [
            {
                "blended_rank": x["blended_rank"],
                "model_rank": x["model_rank"],
                "player": x["player"],
                "team": x["team"],
                "position": x["position"],
                "record": x["record"],
                "rf_vote_share": x["score"],
                "normalized_model_share": x["model_share"],
                "polymarket_prob": x["market_prob"],
                "blended_score": x["blended_score"],
                "market_minus_model_diff": x["market_minus_model"],
            }
            for x in top_blended
        ],
    }


TOOL_REGISTRY = {
    "get_heisman_leaderboard": get_heisman_leaderboard,
    "simulate_heisman_player": simulate_heisman_player,
    "get_market_vs_model_comparison": get_market_vs_model_comparison,
}

TOOLS = [
    {
        "type": "function",
        "name": "get_heisman_leaderboard",
        "description": "Gets the current 2026 Heisman Trophy rankings from our pure stats Random Forest model.",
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
    {
        "type": "function",
        "name": "get_market_vs_model_comparison",
        "description": "Compares our Random Forest model share against live Polymarket implied probabilities and computes hybrid blended rankings for a given market_weight (0.0 to 1.0).",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "market_weight": {"type": "number"},
                "top_n": {"type": "integer"},
            },
            "required": ["market_weight", "top_n"],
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
    market_weight: float = Field(default=0.35, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    reply: str
    response_id: str


@app.get("/")
def serve_frontend():
    return FileResponse("frontend/index.html")


@app.get("/api/watchlist")
def get_watchlist():
    rows, poly_state = build_combined_watchlist()
    return {
        "players": rows,
        "polymarket_live": poly_state["live"],
        "polymarket_updated_at": poly_state["updated_at"],
    }


@app.get("/api/health")
def health_check():
    poly_state = fetch_polymarket_probs()
    return {
        "status": "ok",
        "seasons": SEASONS,
        "win_pct_floor": WIN_PCT_FLOOR,
        "polymarket_live": poly_state["live"],
    }


@app.post("/api/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
def chat_endpoint(request: Request, req: ChatRequest):
    try:
        contextual_instructions = (
            SYSTEM_INSTRUCTIONS
            + f" The user's UI Market Weight slider is currently set to {round(req.market_weight * 100)}% Polymarket / "
            f"{round((1 - req.market_weight) * 100)}% Stats Model (market_weight={req.market_weight:.2f})."
        )
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5.1"),
            instructions=contextual_instructions,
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
                model=os.getenv("OPENAI_MODEL", "gpt-5.1"),
                instructions=contextual_instructions,
                input=tool_outputs,
                tools=TOOLS,
                previous_response_id=response.id,
            )

        return ChatResponse(reply=response.output_text, response_id=response.id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
