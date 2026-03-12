import argparse
from pathlib import Path
import re
import pandas as pd

# -------------------- Label parsing & normalization -------------------- #

_MISSING = {"", "nan", "none", "null", "na"}

def _is_missing(x) -> bool:
    return x is None or str(x).strip().lower() in _MISSING

def normalize_label(s: str) -> str:
    """Readable normalization (lowercase; tidy spaces around separators)."""
    if s is None:
        return ""
    s = str(s).strip()
    if _is_missing(s):
        return ""
    s = s.lower()
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s

def canon_key(s: str) -> str:
    """Canonical key used for voting: collapse separators so ids/names align.
    'Software / Control System' == 'software_control_system' == 'software-control system'
    """
    if s is None:
        return ""
    s = str(s).lower().strip()
    if _is_missing(s):
        return ""
    s = s.replace("/", " ").replace("-", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s

_LABEL_PATTERNS = [
    r"(?i)\blabel\s*:\s*\(?\s*([a-z0-9_/\- ]+)\s*\)?",
    r"(?i)\banswer\s*:\s*\(?\s*([a-z0-9_/\- ]+)\s*\)?",
    r"(?i)\bpredicted\s*category\s*:\s*\(?\s*([a-z0-9_/\- ]+)\s*\)?",
]

def extract_from_text(txt: str) -> str:
    if not isinstance(txt, str):
        return ""
    for pat in _LABEL_PATTERNS:
        m = re.search(pat, txt)
        if m:
            return m.group(1).strip()
    return ""

def choose_label_raw(row: pd.Series) -> str:
    """Pick the best available label string from columns or text."""
    for c in ("pred_label_id", "pred_label_name", "pred_label_text"):
        if c in row:
            v = row[c]
            if pd.notna(v) and not _is_missing(v):
                return str(v).strip()
    # Fallback: parse CoT text
    for c in ("raw_output", "reason"):
        if c in row:
            v = extract_from_text(row[c])
            if v:
                return v
    return ""  # missing

# -------------------- Voting helpers -------------------- #

def majority_with_tiebreak(group: pd.DataFrame, key_col: str, base_variant_col="variant_index"):
    """
    Majority vote over `key_col` within the group (this should be the canonical key).
    Tie-break 1: choose the label predicted by base variant (variant_index==0) if present.
    Tie-break 2: pick the label with lowest average variant_index (more "base-like").
    Final tie: pick lexicographically smallest key for determinism.
    Returns (chosen_key, confidence_float_in_[0,1], valid_votes).
    """
    # consider only non-empty votes
    votes = group[group[key_col] != ""]
    total = max(1, len(group))  # denominator for confidence uses all seen variants
    if votes.empty:
        return "", 0.0, 0  # no valid vote

    vc = votes[key_col].value_counts()
    top_freq = vc.iloc[0]
    candidates = vc[vc == top_freq].index.tolist()

    # Confidence = agreement rate across ALL variants (not just valid)
    confidence = float(top_freq) / total

    if len(candidates) == 1:
        return candidates[0], confidence, int(len(votes))

    # Tie-break 1: prefer base variant's key if among candidates
    base_rows = votes[votes[base_variant_col] == 0]
    if not base_rows.empty and base_rows[key_col].iloc[0] in candidates:
        return base_rows[key_col].iloc[0], confidence, int(len(votes))

    # Tie-break 2: lowest mean variant_index among candidates
    means = (
        votes[votes[key_col].isin(candidates)]
        .groupby(key_col)[base_variant_col].mean()
        .sort_values()
    )
    best = means.index[0]
    # Final tie: lexicographically smallest key
    tied = means[means == means.iloc[0]].index.tolist()
    best = sorted(tied)[0] if len(tied) > 1 else best
    return best, confidence, int(len(votes))

# -------------------- Aggregation per-(ticket, model, method) -------------------- #

def aggregate_variants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-(ticket_id, model_key, method) variant voting, robust to CoT outputs.
    Expects columns:
      ticket_id, model_key, model_name, method, variant_index,
      pred_label_id, pred_label_name, (optional) pred_label_text, reason, raw_output
    Returns one row per (ticket_id, model_key, method) with ensemble columns appended.
    """
    required = [
        "ticket_id", "model_key", "model_name", "method",
        "variant_index", "pred_label_id", "pred_label_name"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    # Prepare working columns
    work = df.copy()
    work["_pred_raw"] = work.apply(choose_label_raw, axis=1)
    work["_pred_norm"] = work["_pred_raw"].map(normalize_label)
    work["_pred_key"]  = work["_pred_norm"].map(canon_key)

    # Useful passthrough (keep GT and context if available)
    passthrough_cols = [c for c in work.columns if c in {
        "subject", "history_excerpt", "normalized_issue_category_gt"
    }]

    rows = []
    for (tid, mk, mn, mtd), g in work.groupby(["ticket_id", "model_key", "model_name", "method"], dropna=False):
        best_key, conf, valid_votes = majority_with_tiebreak(g, "_pred_key", base_variant_col="variant_index")

        if best_key == "":
            # No valid votes: emit empty
            rows.append({
                "ticket_id": tid, "model_key": mk, "model_name": mn, "method": mtd,
                "pred_label_key_ensemble": "",
                "pred_label_id_ensemble": "",
                "pred_label_name_ensemble": "",
                "ensemble_confidence": conf,
                "variants_seen": int(g["variant_index"].nunique()),
                "votes_total": int(g.shape[0]),
                "valid_votes": int(valid_votes),
                **{c: g[c].iloc[0] for c in passthrough_cols}
            })
            continue

        # Pick a representative winner row (prefer base variant)
        win_rows = g[g["_pred_key"] == best_key].copy()
        base = win_rows[win_rows["variant_index"] == 0]
        rep = base.iloc[0] if not base.empty else win_rows.iloc[0]

        # Derive readable/id outputs
        pred_id   = str(rep.get("pred_label_id", "") or "").strip()
        pred_name = str(rep.get("pred_label_name", "") or "").strip()

        # If pred_id is missing but our _pred_norm looks id-like (e.g., contains '_'),
        # use the normalized raw as the id; keep pred_name empty unless name is available.
        if _is_missing(pred_id) and "_" in rep["_pred_norm"]:
            pred_id = rep["_pred_norm"]

        rows.append({
            "ticket_id": tid, "model_key": mk, "model_name": mn, "method": mtd,
            "pred_label_key_ensemble": best_key,                 # canonical vote key
            "pred_label_id_ensemble": pred_id,                   # id if available (or inferred)
            "pred_label_name_ensemble": pred_name,               # human name if available
            "ensemble_confidence": conf,
            "variants_seen": int(g["variant_index"].nunique()),
            "votes_total": int(g.shape[0]),
            "valid_votes": int(valid_votes),
            **{c: g[c].iloc[0] for c in passthrough_cols}
        })

    out = pd.DataFrame(rows)
    return out

# -------------------- Aggregation across models -------------------- #

def aggregate_across_models(df_ens: pd.DataFrame) -> pd.DataFrame:
    """
    Majority vote ACROSS MODELS for each (ticket_id, method).
    Uses the canonical 'pred_label_key_ensemble' to align ids/names.
    Tie-break: pick label from the model with highest per-ticket confidence;
               final tie -> lexicographically smallest key.
    """
    required = ["ticket_id", "method", "model_key",
                "pred_label_key_ensemble", "ensemble_confidence"]
    missing = [c for c in required if c not in df_ens.columns]
    if missing:
        raise ValueError(f"Missing columns for across-model aggregation: {missing}")

    def vote_models(g: pd.DataFrame):
        votes = g[g["pred_label_key_ensemble"] != ""]
        if votes.empty:
            return pd.Series({
                "pred_label_key_across_models": "",
                "across_models_confidence": 0.0
            })
        vc = votes["pred_label_key_ensemble"].value_counts()
        top = vc.iloc[0]
        candidates = vc[vc == top].index.tolist()
        if len(candidates) == 1:
            winner_key = candidates[0]
        else:
            # prefer from the model with highest confidence; final tie lexicographic
            best_row = (votes[votes["pred_label_key_ensemble"].isin(candidates)]
                        .sort_values(["ensemble_confidence", "model_key"],
                                     ascending=[False, True]).iloc[0])
            winner_key = best_row["pred_label_key_ensemble"]
        conf = (votes["pred_label_key_ensemble"] == winner_key).mean()
        return pd.Series({
            "pred_label_key_across_models": winner_key,
            "across_models_confidence": conf
        })

    voted = (df_ens.groupby(["ticket_id", "method"])
                  .apply(vote_models)
                  .reset_index())
    return voted

# -------------------- CLI -------------------- #

def main():
    ap = argparse.ArgumentParser(
        description="Aggregate prompt variants per (ticket, model, method); optionally vote across models."
    )
    ap.add_argument("--pred-csv", required=True,
                    help="Path to a predictions CSV, or a glob (use --glob) to concat multiple files.")
    ap.add_argument("--glob", action="store_true",
                    help="Treat --pred-csv as a glob pattern and concat all matches.")
    ap.add_argument("--out", default=None, help="Output CSV path (auto if omitted).")
    ap.add_argument("--aggregate-across-models", action="store_true",
                    help="After per-model variant ensembling, also vote across models.")
    args = ap.parse_args()

    # Load input(s)
    if args.glob:
        paths = sorted([str(p) for p in Path(".").glob(args.pred_csv)])
        if not paths:
            raise SystemExit(f"No files matched glob: {args.pred_csv}")
    else:
        paths = [args.pred_csv]

    dfs = [pd.read_csv(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True)

    # Per-(ticket, model, method) aggregation
    per_model = aggregate_variants(df)

    # Optional across-models vote
    if args.aggregate_across_models:
        across = aggregate_across_models(per_model)
        final = per_model.merge(across, on=["ticket_id", "method"], how="left")
    else:
        final = per_model

    # Output path
    out_path = args.out
    if not out_path:
        base = "ENSEMBLED_variants"
        if args.aggregate_across_models:
            base += "_and_models"
        method = str(final["method"].iloc[0]) if not final.empty else "unknown"
        out_path = f"outputs/rt_pred_{base}__{method}.csv"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"✅ Wrote {out_path} — rows: {len(final)}")

if __name__ == "__main__":
    main()

# Examples:
# python aggregate_variants.py --pred-csv "outputs/rt_pred_ollama_mistral_small__zero_*.csv" --glob
# python aggregate_variants.py --pred-csv "outputs/rt_pred_ollama_*__zero_*.csv" --glob
# python aggregate_variants.py --pred-csv "outputs/rt_pred_ollama_*__zero_*.csv" --glob --aggregate-across-models
