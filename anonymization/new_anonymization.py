import os
import re
import json
import time
import argparse
import hashlib
from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

# ------------------------- Defaults -------------------------

INPUT_CSV  = "cleaned_rt_tickets.csv"
OUTPUT_CSV = "anonymized_rt_tickets.csv"
QA_SAMPLE_CSV = "anonymization_samples.csv"  # small sample for spot-checks

COLS_TO_ANON = ["Created", "History"]

# Project/Facility specific tokens to aggressively mask
PROJECT_TOKENS = [
    r"\bIL2\b", r"\bYDFA\b", r"\bYDFA\d+\b", r"\bLD\b", r"\bLD\s*driver\b",
    r"\bLD\s*TEC\b", r"\bserial\s*number\b", r"\bserial\s*no\.?\b", r"\bticket\s*number\b",
    r"\bTTF\b", r"\bXFEL\b", r"\bFS\-LA\b", r"\bFS\W*LA\b", r"\bDESY\b",
]
TITLE_TOKENS = [
    r"\bDr\.?\b", r"\bProf\.?\b", r"\bProfessor\b", r"\bDipl\.\-Ing\.?\b", r"\bMSc\b", r"\bPhD\b",
    r"\bHead of\b", r"\bGroup Lead\b", r"\bTeam Lead\b", r"\bEngineer\b", r"\bOperator\b",
    r"\bTechnician\b", r"\bScientist\b",
]

DEFAULT_NUM_CTX = 4096  # fallback if not set in config

def estimate_max_chars_from_ctx(
    num_ctx: int,
    reserve_output_tokens: int = 1024,
    prompt_overhead_tokens: int = 256,
    chars_per_token: int = 4,
) -> int:
    """
    Convert model context (tokens) into a safe max character budget for the INPUT chunk.
    Leaves room for output tokens and prompt overhead so we don't overflow context.
    """
    usable_tokens = max(1024, num_ctx - reserve_output_tokens - prompt_overhead_tokens)
    return usable_tokens * chars_per_token

# ---------------------- Ollama client ----------------------

def _get_ollama_client(host: str):
    try:
        import ollama  
        return ("sdk", ollama.Client(host=host))
    except Exception:
        import requests  
        class _HTTPClient:
            def __init__(self, host): self.host = host.rstrip("/")
            def chat(self, model: str, messages: List[Dict], options: Optional[Dict]=None):
                payload = {"model": model, "messages": messages}
                if options: payload["options"] = options
                r = requests.post(self.host + "/api/chat", json=payload, timeout=180)
                r.raise_for_status()
                data = r.json()
                content = data.get("message", {}).get("content", "")
        
                return {"message": {"content": content}}
        return ("http", _HTTPClient(host))

def run_model(model_cfg: Dict, user_messages: List[Dict], tries: int = 3, backoff: float = 1.5) -> str:
    flavor, client = _get_ollama_client(model_cfg["host"])
    options = (model_cfg.get("params", {}) or {}).copy()

    # Optional env overrides
    if os.environ.get("OLLAMA_NUM_CTX"):
        try: options["num_ctx"] = int(os.environ["OLLAMA_NUM_CTX"])
        except ValueError: pass
    if os.environ.get("OLLAMA_NUM_PREDICT"):
        try: options["num_predict"] = int(os.environ["OLLAMA_NUM_PREDICT"])
        except ValueError: pass

    last_err = None
    for i in range(1, tries+1):
        try:
            resp = client.chat(model=model_cfg["model_name"], messages=user_messages, options=options)
            return resp["message"]["content"]
        except Exception as e:
            last_err = e
            time.sleep(backoff * i)
    raise RuntimeError(f"LLM call failed after {tries} tries: {last_err}")


# ---------------------- Config helpers ----------------------

def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def pick_model(cfg: Dict, model_key: Optional[str]) -> Dict:
    models = cfg["models"]
    if model_key:
        m = next((x for x in models if x["key"] == model_key), None)
        if not m:
            raise ValueError(f"Model key '{model_key}' not found in config.models[].")
    else:
        m = models[0]
    if m["provider"] != "ollama":
        raise NotImplementedError("Only 'ollama' provider is supported.")
    m = {**m}
    m["host"] = os.environ.get("OLLAMA_HOST", m["host"])
    m["model_name"] = os.environ.get("OLLAMA_MODEL", m["model_name"])
    return m

# ---------------------- Deterministic date shift ----------------------

def _hash_to_int(s: str) -> int:
    return int(hashlib.sha256((s or "").encode("utf-8")).hexdigest(), 16)

def shift_datetime_preserving_order(created_str: str, id_val: str) -> Optional[str]:
    """
    Deterministically shift date by [-15, +15] days based on id hash.
    Drop time component by returning ISO date only (yyyy-mm-dd).
    """
    if not created_str or pd.isna(created_str):
        return None
    dt_obj = pd.to_datetime(created_str, utc=False, errors="coerce")
    if pd.isna(dt_obj): return None
    # If id is missing, use created_str to seed hash to keep determinism
    seed = str(id_val) if (id_val is not None and str(id_val) != "") else str(created_str)
    h = _hash_to_int(seed)
    shift_days = (h % 31) - 15  # [-15, +15]
    shifted = (dt_obj + pd.Timedelta(days=shift_days)).date()
    return shifted.isoformat()

# ------------------ Regex pre-masking ---------------------

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
URL_RE   = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:cell\.?|mobile\.?|tel\.?|phone\.?|xt\.?|ext\.?)?\s*(?:[:\-]?\s*)?(\+?\d[\d\s().\-]{6,}\d)", re.IGNORECASE)
ROOM_RE  = re.compile(r"\b[0-9]{1,3}[a-zA-Z]?/[0-9]{1,4}\b")
ADDR_TOKENS_RE = re.compile(r"\b(Building|Bldg\.?|Room|Office|Campus|Gebäude|Baurstr\.?|Notkestr\.?)\b", re.IGNORECASE)
SERIAL_RE = re.compile(r"\b(SN|S/N|Serial(?:\s*No\.?)?)\s*[:#]?\s*[A-Za-z0-9\-_/]{3,}\b", re.IGNORECASE)
TICKET_RE = re.compile(r"\b(Ticket|RT)\s*(ID|No\.?|#)?\s*[:#]?\s*\d{3,}\b", re.IGNORECASE)
NAME_HEUR_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+)\b")

PROJECT_TOKEN_RES = [re.compile(p, re.IGNORECASE) for p in PROJECT_TOKENS]
TITLE_TOKEN_RES   = [re.compile(p, re.IGNORECASE) for p in TITLE_TOKENS]

def pre_mask(text: str) -> str:
    if not text: return text
    text = URL_RE.sub("[URL]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = ROOM_RE.sub("[ROOM]", text)
    text = ADDR_TOKENS_RE.sub("[ADDRESS_TERM]", text)
    text = SERIAL_RE.sub("[SERIAL]", text)
    text = TICKET_RE.sub("[TICKET_ID]", text)
    for rx in PROJECT_TOKEN_RES: text = rx.sub("[PROJECT_ID]", text)
    for rx in TITLE_TOKEN_RES:   text = rx.sub("[TITLE]", text)
    text = NAME_HEUR_RE.sub("[PERSON]", text)
    return text

# ------------------ LLM pass (redaction) ------------------

SYSTEM_PROMPT = """You are an anonymization assistant for sensitive operational tickets.
Your job: return the INPUT text redacted IN-PLACE by replacing identifiable elements with bracketed placeholders.
Keep technical meaning but remove re-identification risk.
DO NOT add explanations or extra text; RETURN ONLY the redacted text.

Redact (replace) with:
- Personal names of ANY kind (first names, last names, nicknames, initials, user handles, non-English names, uncommon spellings): [PERSON]
  • This includes English and non English names from all around the world.
  • Redact even if only one name appears, even if it looks like an uncommon word, and even if it is followed by an email or other info.
- Job titles & affiliations (department/team/unit/institution references): [AFFIL]
- Phone numbers and extensions: [PHONE]
- Email addresses: [EMAIL]
- URLs: [URL]
- Project-specific identifiers (e.g., IL2, YDFA, LD, TEC, serials, ticket IDs, part/driver codes): [PROJECT_ID]
- Institutional addresses, building/room numbers, office markers: [ADDRESS]

Guidelines:
- Be conservative: if in doubt, redact.
- Redact ALL names regardless of language or origin.
- Preserve domain-neutral technical facts (e.g., “laser diode failed”) but remove any IDs linking to a person, team, asset, or building.
- Keep formatting and line breaks.
"""

USER_PROMPT_TEMPLATE = """INPUT:
{chunk}
"""

LLM_CALLS = {"ok": 0, "fail": 0}

def llm_redact(model_cfg: Dict, text: str, max_chars: int = 6000) -> str:
    if not text: return text
    chunks, s = [], text
    while s:
        chunks.append(s[:max_chars]); s = s[max_chars:]

    out_parts: List[str] = []
    for ch in chunks:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(chunk=ch)},
        ]
        try:
            out = run_model(model_cfg, msgs)
            out = URL_RE.sub("[URL]", out)
            out = EMAIL_RE.sub("[EMAIL]", out)
            out = PHONE_RE.sub("[PHONE]", out)
            out = SERIAL_RE.sub("[SERIAL]", out)
            out = TICKET_RE.sub("[TICKET_ID]", out)
            for rx in PROJECT_TOKEN_RES: out = rx.sub("[PROJECT_ID]", out)
            if not out.strip():
                raise RuntimeError("Empty LLM output")
            out_parts.append(out)
            LLM_CALLS["ok"] += 1
        except Exception as e:
            LLM_CALLS["fail"] += 1
            if LLM_CALLS["fail"] <= 5 or LLM_CALLS["fail"] % 50 == 0:
                print(f"[LLM ERROR] {type(e).__name__}: {e}")
            out_parts.append(ch)
    return "".join(out_parts)

# ----------------------- Main logic -----------------------

def anonymize_dataframe(df: pd.DataFrame, model_cfg: Dict) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """
    Returns anonymized df (ALL original columns kept, except Requestors/Requesters which are removed)
    and a small list of QA samples.
    """
    # Ensure required columns exist
    for c in ["Created", "History"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    num_ctx = (model_cfg.get("params", {}) or {}).get("num_ctx", DEFAULT_NUM_CTX)
    max_chars_history = estimate_max_chars_from_ctx(
        num_ctx,
        reserve_output_tokens=(model_cfg.get("params", {}) or {}).get("max_tokens", 1024), 
        prompt_overhead_tokens=256,  
        chars_per_token=4
    )
    # cap to something sane to avoid extreme payloads if you set huge num_ctx:
    max_chars_history = min(max_chars_history, 50000)

    df["Created"] = [
        shift_datetime_preserving_order(row.get("Created"), row.get("id"))
        for _, row in df.iterrows()
    ]
    if "year" in df.columns:
        df["year"] = pd.to_datetime(df["Created"], errors="coerce").dt.year

    red_hist = []
    for val in tqdm(df["History"].astype(str).fillna(""), desc="Anonymizing History"):
        pm = pre_mask(val)
        rd = llm_redact(model_cfg, pm, max_chars=max_chars_history)
        red_hist.append(rd)
    df["History"] = red_hist

    # Drop Requestors/Requesters if present, keep the rest
    cols_to_drop = [c for c in ["Requestors", "Requesters"] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Build small QA sample (first 10 rows)
    samples: List[Dict[str, str]] = []
    for i in range(min(10, len(df))):
        row = df.iloc[i]
        samples.append({
            "Created": str(row.get("Created", "")),
            "History": str(row.get("History", ""))[:500],
        })

    return df, samples


def main():
    parser = argparse.ArgumentParser(description="Anonymize RT tickets with regex + LLM (config-driven). Requestors removed; output only Created & History.")
    parser.add_argument("--config", default="../config.json", help="Path to config.json (default: ../config.json)")
    parser.add_argument("--model-key", default=None, help="Key from config.models[].key")
    parser.add_argument("--input", default=INPUT_CSV, help="Input CSV")
    parser.add_argument("--output", default=OUTPUT_CSV, help="Output CSV")
    parser.add_argument("--qa", default=QA_SAMPLE_CSV, help="QA sample CSV")
    parser.add_argument("--limit", type=int, default=None, help="Limit rows")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = pick_model(cfg, args.model_key)
    print(f"[CONFIG] Host={model_cfg['host']}  Model={model_cfg['model_name']}  Key={model_cfg['key']}")

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if args.limit:
        df = df.head(args.limit).copy()

    anon_df, samples = anonymize_dataframe(df, model_cfg)
    anon_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    if samples:
        pd.DataFrame(samples).to_csv(args.qa, index=False, encoding="utf-8-sig")

    print(f"[STATS] LLM ok={LLM_CALLS['ok']}  fail={LLM_CALLS['fail']}")
    print(f"Saved anonymized dataset to: {args.output}  (all columns kept except Requestors/Requesters)")
    print(f"Saved QA sample (first 10 rows) to: {args.qa}")

    print("Done.")

if __name__ == "__main__":
    main()
