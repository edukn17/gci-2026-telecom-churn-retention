import json
from datetime import datetime
from pathlib import Path

STATE_PATH = Path("/home/eduardo/Proyectos/RetoTokyo/dashboard/state.json")

def load_state():
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_state(state):
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def add_decision(state, phase, title, rationale):
    now = datetime.now().strftime("%H:%M:%S")
    state.setdefault("decisions", []).append({
        "phase": phase,
        "time": now,
        "title": title,
        "rationale": rationale,
    })

def set_phase(state, index, status, detail=None):
    state["phases"][index]["status"] = status
    if detail is not None:
        state["phases"][index]["detail"] = detail
