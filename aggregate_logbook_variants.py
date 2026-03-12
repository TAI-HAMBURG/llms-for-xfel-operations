"""
Aggregate logbook Issue/Not issue predictions across prompt variants (and optionally across models).

Expected input: one or more CSVs produced by logbook_issue_detection_batch.py, e.g.:
  outputs/logbook_pred_ollama_mistral_small__zero_20251001_113000.csv
Each file (one per model) contains ALL prompt variants (column: variant_idx).

This script:
- Produces ONE row per (ls_id, model_key, method) by majority voting across variants.
- Adds ensemble confidence (agreement rate).
- Optionally performs an across-model vote for each (ls_id, method).
- Preserves useful passthrough fields (title, text, ground truth, annotation info).

Usage examples:
  python aggregate_logbook_variants.py \
    --pred-csv "outputs/logbook_pred_*__zero_*.csv" --glob

  python aggregate_logbook_variants.py \
    --pred-csv "outputs/logbook_pred_*__few_*.csv" --glob \
    --aggregate-across-models
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

# ------------------------- helpers -------------------------

def normalize_issue_label(x: Optional[str]) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip().lower()
    if s in {"issue", "issues"}:
        return "Issue"
    if s in {"not issue", "notissue", "no issue", "not an issue"}:
        return "Not issue"
    return None

def label_to_bool(lbl: Optional[str]) -> Optional[bool]:
    if lbl is None:
        return None
    return True if lbl == "Issue" else (False if lbl == "Not issue" else None)

def bool_to_label(v: Optional[bool]) -> Optional[str]:
    if pd.isna(v) or v is None:
        return None
    return "Issue" if bool(v) else "Not issue"

def coerce_variant_idx(df: pd.DataFrame) -> pd.DataFrame:
    # Accept both 'variant_idx' and legacy 'variant_index'
    if "variant_idx" not in df.columns and "variant_index" in df.columns:
        df = df.rename(columns={"variant_index": "variant_idx"})
    if "variant_idx" not in df.columns:
        df["variant_idx"] = 0
    df["variant_idx"] = pd.to_numeric(df["variant_idx"], errors="coerce").fillna(0).astype(int)
    return df

def ensure_pred_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Build pred_issue_label/pred_issue_bool if one is missing
    if "pred_issue_label" not in df.columns and "pred_issue_bool" in df.columns:
        df["pred_issue_label"] = df["pred_issue_bool"].map(bool_to_label)
    if "pred_issue_bool" not in df.columns and "pred_issue_label" in df.columns:
        df["pred_issue_label"] = df["pred_issue_label"].map(normalize_issue_label)
        df["pred_issue_bool"] = df["pred_issue_label"].map(label_to_bool)
    # Normalize labels
    if "pred_issue_label" in df.columns:
        df["pred_issue_label"] = df["pred_issue_label"].map(normalize_issue_label)
    return df

def ensure_ground_truth_bools(df: pd.DataFrame) -> pd.DataFrame:
    # Ground truth in your merged input lives in 'issue_bool' (boolean). If it ended up as string, coerce.
    if "issue_bool" in df.columns:
        # Accept strings like "True"/"False"/"1"/"0"
        def _coerce_gt(v):
            if pd.isna(v):
                return None
            if isinstance(v, (bool,)):
                return bool(v)
            s = str(v).strip().lower()
            if s in {"true", "1", "issue"}:
                return True
            if s in {"false", "0", "not issue", "notissue", "no issue"}:
                return False
            return None
        df["issue_bool"] = df["issue_bool"].map(_coerce_gt)
    return df

# ------------------ voting (variants per model) ------------------

def majority_with_tiebreak(group: pd.DataFrame, label_col: str, base_variant_col="variant_idx"):
    """
    Majority vote over `label_col` within the group (values must be strings "Issue"/"Not issue" or None).
    Tie-breaks:
      1) prefer label from base variant (base_variant_col == 0), if present among candidates
      2) pick label with lowest mean base_variant_col (more "base-like")
      3) lexicographically smallest label
    Returns (chosen_label, confidence_float_in_[0,1])
    """
    # Count, including NaNs to mirror original behavior; then drop NaN from candidates
    vc = group[label_col].value_counts(dropna=False)
    if vc.empty:
        return None, 0.0
    top_freq = vc.iloc[0]
    candidates = [c for c in vc[vc == top_freq].index.tolist() if pd.notna(c)]

    # Confidence is agreement / total rows (including NAs)
    confidence = float(top_freq) / max(1, len(group))

    if len(candidates) == 0:
        return None, confidence
    if len(candidates) == 1:
        return candidates[0], confidence

    # 1) base variant label if present
    base_rows = group[group[base_variant_col] == 0]
    if not base_rows.empty and base_rows[label_col].iloc[0] in candidates:
        return base_rows[label_col].iloc[0], confidence

    # 2) label whose rows have lowest mean variant index
    means = (
        group[group[label_col].isin(candidates)]
        .groupby(label_col)[base_variant_col]
        .mean()
        .sort_values()
    )
    best = means.index[0]
    # 3) final tie on lexicographic order if equal means
    tied = means[means == means.iloc[0]].index.tolist()
    best = sorted(tied)[0] if len(tied) > 1 else best
    return best, confidence

def aggregate_variants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-(ls_id, model_key, method) voting across variants.

    Requires columns:
      ls_id, model_key, method, variant_idx, pred_issue_label (or pred_issue_bool)

    Returns one row per (ls_id, model_key, method) with:
      pred_issue_label_ensemble, pred_issue_bool_ensemble, ensemble_confidence,
      variants_seen, votes_total, and useful passthrough fields (title, text, ground truth, annotations).
    """
    # Normalize required cols
    df = coerce_variant_idx(df)
    df = ensure_pred_columns(df)
    df = ensure_ground_truth_bools(df)

    required = ["ls_id", "model_key", "method", "variant_idx", "pred_issue_label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    # Passthrough: keep a representative row (prefer base variant)
    passthrough_cols = [c for c in df.columns if c in {
        "title", "text", "date", "time", "issue_label", "issue_bool",
        "annotation_id", "annotator", "updated_at", "created_at", "lead_time"
    }]

    # Vote
    agg_lbl = (
        df.groupby(["ls_id", "model_key", "method"])
          .apply(lambda g: majority_with_tiebreak(g, "pred_issue_label"))
    )
    agg_lbl = agg_lbl.apply(pd.Series).rename(columns={0: "pred_issue_label_ensemble",
                                                       1: "ensemble_confidence"})

    # Pick a representative row per group for passthrough fields (prefer base variant)
    df["_rep_rank"] = df.groupby(["ls_id", "model_key", "method"])["variant_idx"].transform(
        lambda s: (s != 0).astype(int) * 1000 + s  # 0 -> best, then lowest idx
    )
    reps = (df.sort_values(["ls_id", "model_key", "method", "_rep_rank"])
              .drop_duplicates(subset=["ls_id", "model_key", "method"], keep="first"))

    out = reps[["ls_id", "model_key", "method"] + passthrough_cols].merge(
        agg_lbl.reset_index(), on=["ls_id", "model_key", "method"], how="left"
    )

    # Derive bool & stats
    out["pred_issue_bool_ensemble"] = out["pred_issue_label_ensemble"].map(label_to_bool)

    stats = (
        df.groupby(["ls_id", "model_key", "method"])
          .agg(variants_seen=("variant_idx", "nunique"),
               votes_total=("variant_idx", "size"))
          .reset_index()
    )
    out = out.merge(stats, on=["ls_id", "model_key", "method"], how="left")

    # Correctness vs ground truth (if present)
    if "issue_bool" in out.columns:
        out["correct_ensemble"] = out.apply(
            lambda r: (None if pd.isna(r["issue_bool"]) or pd.isna(r["pred_issue_bool_ensemble"])
                       else bool(r["issue_bool"]) == bool(r["pred_issue_bool_ensemble"])),
            axis=1
        )

    return out

# ------------------ across-model voting (optional) ------------------

def aggregate_across_models(df_ens: pd.DataFrame) -> pd.DataFrame:
    """
    Majority vote ACROSS MODELS for each (ls_id, method), using model-level ensemble outputs.
    Tie-breaks:
      1) pick label from the model with highest ensemble_confidence,
      2) lexicographically smallest label.
    """
    required = ["ls_id", "method", "pred_issue_label_ensemble", "ensemble_confidence", "model_key"]
    missing = [c for c in required if c not in df_ens.columns]
    if missing:
        raise ValueError(f"Missing columns for across-model aggregation: {missing}")

    def vote_models(g: pd.DataFrame):
        vc = g["pred_issue_label_ensemble"].value_counts(dropna=False)
        if vc.empty:
            return pd.Series({"pred_issue_label_across_models": None, "across_models_confidence": 0.0})
        top = vc.iloc[0]
        candidates = [c for c in vc[vc == top].index.tolist() if pd.notna(c)]
        if len(candidates) == 0:
            return pd.Series({"pred_issue_label_across_models": None, "across_models_confidence": 0.0})
        if len(candidates) == 1:
            winner = candidates[0]
        else:
            # prefer the candidate that appears in the row with max ensemble_confidence
            best_row = (g[g["pred_issue_label_ensemble"].isin(candidates)]
                        .sort_values(["ensemble_confidence", "model_key"], ascending=[False, True])
                        .iloc[0])
            winner = best_row["pred_issue_label_ensemble"]
        conf = (g["pred_issue_label_ensemble"] == winner).mean()
        return pd.Series({"pred_issue_label_across_models": winner,
                          "across_models_confidence": conf})

    voted = df_ens.groupby(["ls_id", "method"]).apply(vote_models).reset_index()
    voted["pred_issue_bool_across_models"] = voted["pred_issue_label_across_models"].map(label_to_bool)
    return voted

# ------------------ CLI ------------------

def main():
    ap = argparse.ArgumentParser(description="Aggregate per-variant (and optionally across-model) logbook predictions.")
    ap.add_argument("--pred-csv", required=True,
                    help="Path to a predictions CSV (one model’s run with all variants) "
                         "OR a glob like 'outputs/logbook_pred_*__zero_*.csv'.")
    ap.add_argument("--glob", action="store_true",
                    help="Treat --pred-csv as a glob and concat all matches.")
    ap.add_argument("--out", default=None, help="Output CSV path (auto if omitted).")
    ap.add_argument("--aggregate-across-models", action="store_true",
                    help="After per-model ensembling, also vote across models.")
    args = ap.parse_args()

    # Load
    if args.glob:
        paths = sorted(str(p) for p in Path(".").glob(args.pred_csv))
        if not paths:
            raise SystemExit(f"No files matched glob: {args.pred_csv}")
        dfs = [pd.read_csv(p) for p in paths]
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_csv(args.pred_csv)

    # Per-model ensemble
    per_model = aggregate_variants(df)

    # Across-model ensemble (optional)
    if args.aggregate_across_models:
        across = aggregate_across_models(per_model)
        final = per_model.merge(across, on=["ls_id", "method"], how="left")
        # correctness vs ground truth for across-model vote
        if "issue_bool" in final.columns:
            final["correct_across_models"] = final.apply(
                lambda r: (None if pd.isna(r.get("issue_bool")) or pd.isna(r.get("pred_issue_bool_across_models"))
                           else bool(r["issue_bool"]) == bool(r["pred_issue_bool_across_models"])),
                axis=1
            )
    else:
        final = per_model

    # Output path
    if args.out:
        out_path = args.out
    else:
        base = "logbook_pred_ENSEMBLED_variants"
        if args.aggregate_across_models:
            base += "_and_models"
        # Try to infer method
        method = (str(final["method"].iloc[0]) if not final.empty else "unknown")
        out_path = f"outputs/{base}__{method}.csv"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"✅ Wrote {out_path} — rows: {len(final)}")

if __name__ == "__main__":
    main()
