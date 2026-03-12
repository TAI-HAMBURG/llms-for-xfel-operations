import os
import re
import json
import argparse
import datetime as dt
from typing import Dict, List, Tuple, Optional

import pandas as pd
from tqdm import tqdm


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
                r = requests.post(self.host + "/api/chat", json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                content = data.get("message", {}).get("content", "")
                return {"message": {"content": content}}
        return ("http", _HTTPClient(host))

# --------------------------
# Config & utilities
# --------------------------
def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_outputs_dir(cfg: Dict) -> str:
    out_dir = cfg["paths"]["outputs_dir"]
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def pick_csv_path(cfg: Dict, override: Optional[str] = None) -> str:
    if override:
        if os.path.exists(override):
            print(f"📄 Using CSV (override): {override}")
            return override
        raise FileNotFoundError(f"--csv provided but not found: '{override}'")

    p = cfg["paths"]["rt_csv_anonymized"]
    if os.path.exists(p):
        print(f"📄 Using CSV (config): {p}")
        return p

    d = os.path.dirname(p) or "."
    base = os.path.basename(p)
    candidates = []

    if base.endswith(".anonymized.csv"):
        candidates.append(os.path.join(d, base.replace(".anonymized.csv", ".anonymized.hybrid.csv")))
    if base == "anonymized_dataset.csv":
        candidates.append(os.path.join(d, "anonymized_dataset.hybrid.csv"))

    candidates += [
        os.path.join(d, "cleaned_rt_tickets.anonymized.csv"),
        os.path.join(d, "cleaned_rt_tickets.anonymized.hybrid.csv"),
        os.path.join(d, "dataset.csv"),
    ]

    for c in candidates:
        if os.path.exists(c):
            print(f"📄 Using CSV (fallback): {c}")
            return c

    tried = [p] + candidates
    raise FileNotFoundError("Could not resolve an input CSV. Tried:\n  - " + "\n  - ".join(tried))


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def truncate(s: str, max_chars: int) -> str:
    s = s or ""
    return s if len(s) <= max_chars else s[:max_chars] + " …"

def parse_label_reason(text: str) -> Tuple[str, str]:
    m1 = re.search(r"(?i)\bLabel\s*:\s*(.+)", text)
    m2 = re.search(r"(?i)\bReason\s*:\s*(.+)", text)
    lbl = re.split(r"(?i)\bReason\s*:", m1.group(1).strip())[0].strip() if m1 else ""
    rsn = (m2.group(1).strip().splitlines() or [""])[0] if m2 else ""
    return lbl, rsn

def build_labels_with_defs(rt_labels: List[Dict]) -> Tuple[str, Dict[str, str]]:
    lines = []
    name_or_id_to_id = {}
    for lab in rt_labels:
        _id, name, definition = lab["id"], lab["name"], lab["definition"]
        lines.append(f"- {name} ({_id}): {definition}")
        name_or_id_to_id[name.lower()] = _id
        name_or_id_to_id[_id.lower()] = _id
    return "\n".join(lines), name_or_id_to_id

def make_alias_map(rt_labels: List[Dict]) -> Dict[str, str]:
    name_to_id = {lab["name"].lower(): lab["id"] for lab in rt_labels}
    aliases = {
        "hardware failure": name_to_id.get("electronics / computer hardware", "electronics_computer_hardware"),
        "computer hardware": name_to_id.get("electronics / computer hardware", "electronics_computer_hardware"),
        "software update": name_to_id.get("software / control system", "software_control_system"),
        "software/control system": name_to_id.get("software / control system", "software_control_system"),
        "control system": name_to_id.get("software / control system", "software_control_system"),
        "timing": name_to_id.get("synchronization / timing", "synchronization_timing"),
        "synchronization": name_to_id.get("synchronization / timing", "synchronization_timing"),
        "info": name_to_id.get("other / information", "other_information"),
        "other": name_to_id.get("other / information", "other_information"),
        "interlock": name_to_id.get("interlock system", "interlock_system"),
        "laser protection": name_to_id.get("laser protection system", "laser_protection_system"),
        "lps": name_to_id.get("laser protection system", "laser_protection_system"),
        "alignment": name_to_id.get("alignment", "alignment"),
        "optical damage": name_to_id.get("optical_damage", "optical_damage"),
        "pump laser": name_to_id.get("pump laser", "pump_laser"),
        "infrastructure": name_to_id.get("infrastructure", "infrastructure"),
        "chiller": name_to_id.get("chiller / cooling water", "chiller_cooling_water"),
        "cooling": name_to_id.get("chiller / cooling water", "chiller_cooling_water"),
        "oscillator": name_to_id.get("oscillator", "oscillator"),
    }
    return {k.lower(): v for k, v in aliases.items()}

def best_label_match(pred_text: str, allowed_map: Dict[str, str], alias_map: Dict[str, str]) -> str:
    if not pred_text:
        return ""
    p = pred_text.lower().strip()
    if p in alias_map:
        return alias_map[p]
    if p in allowed_map:
        return allowed_map[p]
    tokens = p.split()
    best_key, best_score = "", -1
    for k in allowed_map.keys():
        score = sum(1 for t in tokens if t in k)
        if score > best_score:
            best_key, best_score = k, score
    return allowed_map.get(best_key, "") if best_score > 0 else ""

# --------------------------
# Prompt builders (zero, few, chain_of_thought)
# --------------------------
def _normalize_method(method: str) -> str:
    m = (method or "zero").strip().lower()
    if m in {"zero", "few", "chain_of_thought"}:
        return m
    if m in {"cot", "chain"}:
        return "chain_of_thought"
    if m == "classaware":
        print("⚠️  'classaware' is deprecated. Using 'chain_of_thought' instead.")
        return "chain_of_thought"
    raise ValueError(f"Unknown method '{method}', expected one of: zero, few, chain_of_thought")

def build_prompt(cfg: Dict, subject: str, history: str, method: str) -> str:
    rt_labels = cfg["labels"]["rt_issue_categories"]
    labels_block, _ = build_labels_with_defs(rt_labels)

    prompts = cfg["prompts"]["rt_ticket_classification"]
    method = _normalize_method(method)

    if method == "few":
        examples = cfg["few_shot_examples"]["rt_ticket_classification"]
        tmpl = prompts["few_shot"]
        lines = []
        for e in examples:
            lines.append(
                f"Subject: \"\"\"{e.get('subject','')}\"\"\"\n"
                f"History: \"\"\"{e.get('history','')}\"\"\"\n"
                f"Label: {e.get('label','')}\n"
                f"Reason: {e.get('rationale','')}\n---"
            )
        few_shot_block = "\n".join(lines)
        return (tmpl
                .replace("{LABELS_WITH_DEFS}", labels_block)
                .replace("{FEW_SHOT_BLOCK}", few_shot_block)
                .replace("{TEXT_SUBJECT}", subject or "")
                .replace("{TEXT_HISTORY}", history or ""))

    elif method == "chain_of_thought":
        tmpl = prompts["chain_of_thought"]
        return (tmpl
                .replace("{LABELS_WITH_DEFS}", labels_block)
                .replace("{TEXT_SUBJECT}", subject or "")
                .replace("{TEXT_HISTORY}", history or ""))

    elif method == "zero":
        tmpl = prompts["zero_shot"]
        return (tmpl
                .replace("{LABELS_WITH_DEFS}", labels_block)
                .replace("{TEXT_SUBJECT}", subject or "")
                .replace("{TEXT_HISTORY}", history or ""))

    else:
        raise ValueError(f"Unknown method '{method}'")

import hashlib
def _hash(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]

def collect_templates(cfg: Dict, method: str) -> List[str]:
    prompts = cfg["prompts"]["rt_ticket_classification"]
    method = _normalize_method(method)

    if method == "few":
        base = prompts["few_shot"]
        variants = prompts.get("few_shot_variants", [])
    elif method == "chain_of_thought":
        base = prompts["chain_of_thought"]
        variants = prompts.get("chain_of_thought_variants", [])
    elif method == "zero":
        base = prompts["zero_shot"]
        variants = prompts.get("zero_shot_variants", [])
    else:
        raise ValueError(f"Unknown method '{method}'")

    return [base] + list(variants)

def build_prompt_from_template(tmpl: str, cfg: Dict, subject: str, history: str, method: str) -> str:
    rt_labels = cfg["labels"]["rt_issue_categories"]
    labels_block, _ = build_labels_with_defs(rt_labels)
    method = _normalize_method(method)

    if method == "few":
        examples = cfg["few_shot_examples"]["rt_ticket_classification"]
        lines = []
        for e in examples:
            lines.append(
                f"Subject: \"\"\"{e.get('subject','')}\"\"\"\n"
                f"History: \"\"\"{e.get('history','')}\"\"\"\n"
                f"Label: {e.get('label','')}\n"
                f"Reason: {e.get('rationale','')}\n---"
            )
        few_shot_block = "\n".join(lines)
        return (tmpl
                .replace("{LABELS_WITH_DEFS}", labels_block)
                .replace("{FEW_SHOT_BLOCK}", few_shot_block)
                .replace("{TEXT_SUBJECT}", subject or "")
                .replace("{TEXT_HISTORY}", history or ""))

    else:
        return (tmpl
                .replace("{LABELS_WITH_DEFS}", labels_block)
                .replace("{TEXT_SUBJECT}", subject or "")
                .replace("{TEXT_HISTORY}", history or ""))

# --------------------------
# Model runner
# --------------------------
def pick_model(cfg: Dict, model_key: Optional[str]) -> Dict:
    models = cfg["models"]
    if model_key:
        m = next((x for x in models if x["key"] == model_key), None)
        if not m:
            raise ValueError(f"Model key '{model_key}' not found.")
    else:
        m = models[0]
    if m["provider"] != "ollama":
        raise NotImplementedError("Only 'ollama' provider supported.")
    return m

def run_model(m: Dict, user_text: str) -> str:
    flavor, client = _get_ollama_client(m["host"])
    options = m.get("params", {}) or {}
    messages = [{"role": "user", "content": user_text}]
    resp = client.chat(model=m["model_name"], messages=messages, options=options)
    return resp["message"]["content"]

def sanitize_for_path(s: str) -> str:
    s = s.replace(" ", "_").replace("/", "_").replace(":", "_")
    return re.sub(r"[^A-Za-z0-9._\-]+", "_", s)

# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser(description="RT Ticket Classification (predictions only)")
    ap.add_argument("--config", default="config.json", help="Path to config.json")
    ap.add_argument("--model-key", default=None, help="Key from config.models[].key")
    ap.add_argument("--method", default="zero",
                    choices=["zero", "few", "chain_of_thought", "classaware"],
                    help="Prompting method (use 'chain_of_thought'; 'classaware' is deprecated)")
    ap.add_argument("--limit", type=int, default=None, help="Limit rows for quick run")
    ap.add_argument("--max-history-chars", type=int, default=6000, help="Truncate History to this many chars")
    ap.add_argument("--csv", default=None, help="Optional CSV path override (bypasses config path resolver)")
    ap.add_argument("--variant-index", type=int, default=None,
                    help="Template index: 0=base, 1..N=variant k. If omitted, runs base unless --all-variants.")
    ap.add_argument("--all-variants", action="store_true",
                    help="Run base prompt + all variants for the chosen method.")

    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_outputs_dir(cfg)
    csv_path = pick_csv_path(cfg, override=args.csv)

    df = pd.read_csv(csv_path)
    required = ["id", "Subject", "History"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}. Found: {list(df.columns)}")

    rt_labels = cfg["labels"]["rt_issue_categories"]
    _, allowed_map = build_labels_with_defs(rt_labels)
    alias_map = make_alias_map(rt_labels)
    name_by_id = {x["id"]: x["name"] for x in rt_labels}


    n_total = len(df) if args.limit is None else min(args.limit, len(df))
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    model_cfg = pick_model(cfg, args.model_key)
    model_key = model_cfg["key"]
    model_name = model_cfg["model_name"]

    canonical_method = _normalize_method(args.method)
    fname_tag = f"{sanitize_for_path(model_key)}__{sanitize_for_path(canonical_method)}"

    # filenames (predictions only)
    out_csv = os.path.join(out_dir, f"rt_pred_{fname_tag}_{ts}.csv")

    rows = []

    print(f"🔎 Classifying {n_total} tickets from {csv_path}")
    print(f"🧪 Model: {model_key} ({model_name}) | Method: {canonical_method}")

    # Prepare templates
    all_templates = collect_templates(cfg, canonical_method)  # [base, *variants]
    if args.variant_index is not None:
        if args.variant_index < 0 or args.variant_index >= len(all_templates):
            raise ValueError(f"--variant-index out of range. Got {args.variant_index}, "
                             f"but available indices are 0..{len(all_templates)-1}")
        template_plan = [(args.variant_index, all_templates[args.variant_index])]
    elif args.all_variants:
        template_plan = list(enumerate(all_templates))
    else:
        template_plan = [(0, all_templates[0])]

    variant_total = len(template_plan)
    if len(template_plan) == 1:
        v_idx = template_plan[0][0]
        fname_tag = f"{fname_tag}__v{v_idx}"
        out_csv = os.path.join(out_dir, f"rt_pred_{fname_tag}_{ts}.csv")

    print(f"🧪 Variants: {variant_total} "
          f"({'all' if args.all_variants else ('idx='+str(args.variant_index) if args.variant_index is not None else 'base only')})")

    for _, r in tqdm(df.head(n_total).iterrows(), total=n_total, desc="Classifying", unit="ticket"):
        tid = str(r["id"])
        subject = normalize_ws(str(r["Subject"]))
        history = normalize_ws(str(r.get("History", "")))
        history_used = truncate(history, args.max_history_chars)

        for variant_index, tmpl in template_plan:
            prompt = build_prompt_from_template(tmpl, cfg, subject, history_used, canonical_method)
            prompt_chars = len(prompt)
            prompt_hash = _hash(prompt.split("\n", 1)[0] + str(len(prompt)))

            tries, output = 0, ""
            while True:
                tries += 1
                try:
                    output = run_model(model_cfg, prompt)
                    break
                except Exception as e:
                    if tries >= 3:
                        output = f"ERROR: {e}"
                        break

            pred_text, reason = parse_label_reason(output)
            canonical_id = best_label_match(pred_text, allowed_map, alias_map)

            # --- Canonicalize output to exact schema value ---
            if canonical_id:
                pred_name = name_by_id.get(canonical_id, "")
                # Choose ONE of these two lines for your CSV canonical output:
                pred_label_text_out = pred_name          # exact CATEGORY NAME from schema
                # pred_label_text_out = canonical_id     # or exact CATEGORY ID from schema
            else:
                pred_name = ""
                pred_label_text_out = ""  # or "__INVALID__" if you prefer

            gt = r.get("Normalized Issue Category", "")

            rows.append({
                "ticket_id": tid,
                "subject": subject,
                "history_excerpt": history_used,
                "model_key": model_key,
                "model_name": model_name,
                "method": canonical_method,
                "variant_index": variant_index,
                "variant_total": variant_total,
                "prompt_template_hash": prompt_hash,
                "prompt_chars": prompt_chars,
                # ↓↓↓ canonicalized field written to CSV
                "pred_label_text": pred_label_text_out,
                "pred_label_id": canonical_id,
                "pred_label_name": pred_name,
                "reason": reason,
                "raw_output": output,
                "normalized_issue_category_gt": gt
            })


        # progressive save
        if len(rows) % 5 == 0 or len(rows) == n_total * variant_total:
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    # final save
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"💾 Predictions: {out_csv}")
    print("🎉 Done.")

if __name__ == "__main__":
    main()
