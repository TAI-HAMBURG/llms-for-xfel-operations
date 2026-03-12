import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd
import requests


# ----------------------------- utils -----------------------------

def safe_strip(x) -> str:
    """Return a clean string; treat NaN/None as empty; avoid 'nan' literal."""
    try:
        if x is None or pd.isna(x):
            return ""
    except Exception:
        pass
    if isinstance(x, str):
        return x.strip()
    return str(x).strip()


# ----------------------------- Prompt building -----------------------------

def labels_with_defs_binary(cfg: dict) -> str:
    items = cfg["labels"]["binary_issue_detection"]
    return "\n".join([f"- {it['name']}: {it['definition']}" for it in items])

def few_shot_block_binary(cfg: dict) -> str:
    shots = cfg.get("few_shot_examples", {}).get("logbook_issue_detection", [])
    if not shots:
        return ""
    parts = []
    for ex in shots:
        content = safe_strip(ex.get("content"))
        image_summary = safe_strip(ex.get("image_summary"))
        label = safe_strip(ex.get("label"))
        rationale = safe_strip(ex.get("rationale"))
        parts.append(
            f'Content: """{content}"""\n'
            f'OCR: """{image_summary}"""\n'
            f"Label: {label}\n"
            f"Reason: {rationale}"
        )
    return "\n\n".join(parts)

def build_prompt(cfg: dict, method: str, variant_idx: Optional[int], text_content: str) -> str:
    pcfg = cfg["prompts"]["logbook_issue_detection"]
    labels_defs = labels_with_defs_binary(cfg)

    if method == "zero":
        base = pcfg["zero_shot"]
        variants = pcfg.get("zero_shot_variants", [])
    elif method == "few":
        base = pcfg["few_shot"]
        variants = pcfg.get("few_shot_variants", [])
    else:
        raise ValueError("method must be 'zero' or 'few'")

    tmpl = variants[variant_idx] if (variants and variant_idx is not None and 0 <= variant_idx < len(variants)) else base
    prompt = tmpl.replace("{LABELS_WITH_DEFS}", labels_defs)
    prompt = prompt.replace("{TEXT_CONTENT}", text_content)
    if method == "few":
        prompt = prompt.replace("{FEW_SHOT_BLOCK}", few_shot_block_binary(cfg))
    # No images in this dataset
    prompt = prompt.replace("{TEXT_IMAGE_SUMMARY}", "")
    return prompt


# ----------------------------- Model calling -------------------------------

def get_model_cfg(cfg: dict, model_key: str) -> dict:
    for m in cfg["models"]:
        if m["key"] == model_key:
            return m
    raise KeyError(f"Model key '{model_key}' not found in config.")

def call_ollama(model_cfg: dict, prompt: str, timeout: int = 120) -> str:
    url = model_cfg["host"].rstrip("/") + "/api/generate"
    payload = {
        "model": model_cfg["model_name"],
        "prompt": prompt,
        "stream": False,
        "options": model_cfg.get("params", {}) or {}
    }
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "")


# ------------------------------ Parsing LLM --------------------------------

def parse_label_reason(text: str) -> Tuple[Optional[str], Optional[str]]:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    label_val, reason_val = None, None
    for ln in lines:
        low = ln.lower()
        if low.startswith("label:"):
            label_val = ln.split(":", 1)[1].strip()
        elif low.startswith("reason:"):
            reason_val = ln.split(":", 1)[1].strip()

    if label_val:
        lv = label_val.strip().lower()
        if lv in {"issue", "issues"}:
            label_val = "Issue"
        elif lv in {"not issue", "notissue", "not an issue", "no issue"}:
            label_val = "Not issue"
    return label_val, reason_val

def label_to_bool(label: Optional[str]) -> Optional[bool]:
    if not label:
        return None
    s = label.strip().lower()
    if s == "issue":
        return True
    if s == "not issue":
        return False
    return None


# ----------------------------- Per-model runner -----------------------------

def run_for_model_sequential(
    cfg: dict,
    df: pd.DataFrame,
    model_key: str,
    method: str,
    variant_indices: List[Optional[int]],
    title_plus_text: bool,
    retry: int,
    sleep: float,
    timestamp: str,
    show_progress: bool,
    use_tqdm: bool,
) -> str:
    """Run all variants for one model sequentially and write a single CSV."""
    # Optional tqdm
    tqdm = None
    if use_tqdm:
        try:
            from tqdm import tqdm as _tqdm  # type: ignore
            tqdm = _tqdm
        except Exception:
            tqdm = None

    model_cfg = get_model_cfg(cfg, model_key)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []

    for vi in variant_indices:
        iterable = df.iterrows()
        if tqdm is not None:
            iterable = tqdm(
                df.iterrows(), total=len(df),
                desc=f"{model_key} | v{vi if vi is not None else '-'}"
            )

        for i, (_, row) in enumerate(iterable):
            ls_id = row.get("ls_id")
            title = safe_strip(row.get("title"))
            text = safe_strip(row.get("text"))
            date = safe_strip(row.get("date"))
            time_ = safe_strip(row.get("time"))

            # ground truth passthrough (if present)
            gt_issue_label = row.get("issue_label") if "issue_label" in df.columns else None
            gt_issue_bool = row.get("issue_bool") if "issue_bool" in df.columns else None
            annotation_id = row.get("annotation_id") if "annotation_id" in df.columns else None
            annotator = row.get("annotator") if "annotator" in df.columns else None
            updated_at = row.get("updated_at") if "updated_at" in df.columns else None
            created_at = row.get("created_at") if "created_at" in df.columns else None
            lead_time = row.get("lead_time") if "lead_time" in df.columns else None

            content = (title + "\n\n" + text).strip() if title_plus_text else text
            prompt = build_prompt(cfg, method, vi if vi is not None else 0, content)

            t0 = time.time()
            resp_text = None
            last_err = None
            for attempt in range(retry + 1):
                try:
                    resp_text = call_ollama(model_cfg, prompt)
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(0.6 * (attempt + 1))
            latency = time.time() - t0

            if resp_text is None:
                pred_label, pred_bool, reason = None, None, f"ERROR: {last_err}"
            else:
                label, reason = parse_label_reason(resp_text)
                pred_label = label
                pred_bool = label_to_bool(label)
                if pred_bool is None:
                    reason = f"(Invalid label) {(reason or '').strip() or 'Could not parse expected format.'}"

            correct = None
            if gt_issue_bool is not None and pd.notna(gt_issue_bool) and pred_bool is not None:
                try:
                    correct = bool(pred_bool) == bool(gt_issue_bool)
                except Exception:
                    correct = None

            all_rows.append({
                # Original input cols
                "ls_id": ls_id, "title": title, "text": text, "date": date, "time": time_,
                "issue_label": gt_issue_label, "issue_bool": gt_issue_bool,
                "annotation_id": annotation_id, "annotator": annotator,
                "updated_at": updated_at, "created_at": created_at, "lead_time": lead_time,

                # Model / prompting
                "model_key": model_key, "method": method, "variant_idx": vi,

                # Predictions
                "pred_issue_label": pred_label,
                "pred_issue_bool": pred_bool,
                "correct": correct,

                # Telemetry
                "reason": reason,
                "latency_s": round(latency, 3),
                "raw_response": (resp_text.splitlines()[0][:400] if resp_text else None),
                "prompt_chars": len(prompt),
            })

            # Lightweight console progress if tqdm isn't available
            if show_progress and tqdm is None and ((i + 1) % 25 == 0 or (i + 1) == len(df)):
                print(f"[{model_key} v{vi if vi is not None else '-'}] {i+1}/{len(df)} rows processed")

            if sleep:
                time.sleep(sleep)

    # Write ONE file per model containing ALL variants
    out_df = pd.DataFrame(all_rows)
    out_name = f"logbook_pred_{model_key}__{method}_{timestamp}.csv"
    out_path = out_dir / out_name
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    n_valid = out_df["pred_issue_bool"].notna().sum()
    print(f"[{model_key}] Saved {out_path} rows={len(out_df)} valid_preds={n_valid}")
    return str(out_path)


# ---------------------------------- Main -----------------------------------

def main():
    ap = argparse.ArgumentParser(description="Sequential logbook Issue/Not issue across all models (no multiprocessing).")
    ap.add_argument("--config", required=True, help="Path to config JSON.")
    ap.add_argument("--csv", required=True, help="Path to merged logbook CSV (with ground truth).")
    ap.add_argument("--method", choices=["zero", "few"], default="zero", help="Prompt method.")
    ap.add_argument("--variant", type=int, default=None, help="Single variant index (0-based).")
    ap.add_argument("--all-variants", action="store_true", help="Run all variants for the chosen method.")
    ap.add_argument("--limit", type=int, default=None, help="Process only first N rows.")
    ap.add_argument("--skip", type=int, default=0, help="Skip first N rows.")
    ap.add_argument("--title_plus_text", action="store_true",
                    help="Use 'title\\n\\ntext' as input content (recommended).")
    ap.add_argument("--retry", type=int, default=2, help="Retries per request.")
    ap.add_argument("--sleep", type=float, default=0.2, help="Sleep seconds between requests per row.")
    ap.add_argument("--show-progress", action="store_true",
                    help="Print periodic progress lines per model.")
    ap.add_argument("--use-tqdm", action="store_true",
                    help="Use tqdm progress bars if installed.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    models = [m["key"] for m in cfg["models"]]
    if not models:
        raise ValueError("No models found in config.models")

    df = pd.read_csv(args.csv)
    needed = {"ls_id", "title", "text"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Slice
    if args.skip or args.limit:
        df = df.iloc[args.skip : (None if args.limit is None else args.skip + args.limit)].copy()

    # Build variant indices
    if args.all_variants:
        method_key = "zero_shot_variants" if args.method == "zero" else "few_shot_variants"
        variants = cfg["prompts"]["logbook_issue_detection"].get(method_key, [])
        variant_indices = list(range(len(variants))) if variants else [None]
    else:
        variant_indices = [args.variant]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Sequentially process each model
    out_files = []
    for model_key in models:
        print(f"\n=== Running model: {model_key} | method: {args.method} | variants: {variant_indices} ===")
        out_path = run_for_model_sequential(
            cfg=cfg,
            df=df,
            model_key=model_key,
            method=args.method,
            variant_indices=variant_indices,
            title_plus_text=args.title_plus_text,
            retry=args.retry,
            sleep=args.sleep,
            timestamp=timestamp,
            show_progress=args.show_progress,
            use_tqdm=args.use_tqdm,
        )
        out_files.append(out_path)

    print("\nAll done. Files:")
    for p in out_files:
        print(" -", p)


if __name__ == "__main__":
    main()
