import os
import json
import argparse
import datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)

def ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")

def build_label_maps(cfg: Dict) -> Tuple[Dict[str, str], List[str], Dict[str, str]]:
    labs = cfg["labels"]["rt_issue_categories"]
    canon_map, ordered_ids, id_to_name = {}, [], {}
    for lab in labs:
        lid = lab["id"]; name = lab["name"]
        ordered_ids.append(lid)
        canon_map[lid.lower()] = lid
        canon_map[name.lower()] = lid
        id_to_name[lid] = name
    return canon_map, ordered_ids, id_to_name

def to_canonical_id(x: str, canon_map: Dict[str, str]) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "__unknown__"
    key = str(x).strip().lower()
    return canon_map.get(key, "__unknown__")

def sanitize_for_path(s: str) -> str:
    s = str(s)
    s = s.replace(" ", "_").replace("/", "_").replace(":", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in s)

def evaluate(pred_csv: str, cfg_path: str, out_dir: str, timings_csv: str = None) -> None:
    cfg = load_config(cfg_path)
    ensure_dir(out_dir)
    df = pd.read_csv(pred_csv)

    if "normalized_issue_category_gt" not in df.columns:
        raise ValueError("Ground truth column 'normalized_issue_category_gt' not found.")

    canon_map, ordered_ids, id_to_name = build_label_maps(cfg)

    pred_col = "pred_label_id" if "pred_label_id" in df.columns else (
        "pred_label_name" if "pred_label_name" in df.columns else None
    )
    if pred_col is None:
        raise ValueError("No prediction column found. Expected 'pred_label_id' or 'pred_label_name'.")

    y_true_id = df["normalized_issue_category_gt"].apply(lambda v: to_canonical_id(v, canon_map))
    y_pred_id = df[pred_col].apply(lambda v: to_canonical_id(v, canon_map))

    df["_y_true_id"] = y_true_id
    df["_y_pred_id"] = y_pred_id
    df["_y_true_name"] = df["_y_true_id"].map(id_to_name).fillna("(unknown)")
    df["_y_pred_name"] = df["_y_pred_id"].map(id_to_name).fillna("(unknown)")

    labels_for_cm = ordered_ids + ["__unknown__"]

    acc = accuracy_score(y_true_id, y_pred_id)
    f1_macro = f1_score(y_true_id, y_pred_id, average="macro", labels=labels_for_cm, zero_division=0)
    f1_micro = f1_score(y_true_id, y_pred_id, average="micro", labels=labels_for_cm, zero_division=0)
    f1_weighted = f1_score(y_true_id, y_pred_id, average="weighted", labels=labels_for_cm, zero_division=0)

    report = classification_report(
        y_true_id, y_pred_id, labels=labels_for_cm, digits=4, zero_division=0, output_dict=True
    )
    report_txt = classification_report(
        y_true_id, y_pred_id, labels=labels_for_cm, digits=4, zero_division=0
    )

    per_class = []
    for lid in labels_for_cm:
        if lid in report and isinstance(report[lid], dict) and "precision" in report[lid]:
            per_class.append({
                "label_id": lid,
                "label_name": id_to_name.get(lid, "(unknown)"),
                "precision": report[lid]["precision"],
                "recall": report[lid]["recall"],
                "f1": report[lid]["f1-score"],
                "support": int(report[lid]["support"]),
            })
    per_class_df = pd.DataFrame(per_class)

    cm = confusion_matrix(y_true_id, y_pred_id, labels=labels_for_cm)
    cm_df = pd.DataFrame(cm, index=[f"true:{x}" for x in labels_for_cm], columns=[f"pred:{x}" for x in labels_for_cm])

    mis = df[df["_y_true_id"] != df["_y_pred_id"]].copy()
    keep = [c for c in ["ticket_id","id","subject","Subject","reason","raw_output",
                        "normalized_issue_category_gt","pred_label_id","pred_label_name",
                        "model_key","model_name","method"] if c in mis.columns]
    mis_out = mis[keep + ["_y_true_id","_y_true_name","_y_pred_id","_y_pred_name"]]

    # ----- filename stamping by model+method (if uniquely defined) -----
    tag_model = "mixedModel"
    tag_method = "mixedMethod"
    if "model_key" in df.columns and df["model_key"].nunique() == 1:
        tag_model = sanitize_for_path(df["model_key"].iloc[0])
    elif "model_name" in df.columns and df["model_name"].nunique() == 1:
        tag_model = sanitize_for_path(df["model_name"].iloc[0])

    if "method" in df.columns and df["method"].nunique() == 1:
        tag_method = sanitize_for_path(df["method"].iloc[0])

    tag = f"{tag_model}__{tag_method}_{ts()}"
    base = os.path.splitext(os.path.basename(pred_csv))[0]

    report_json_path = os.path.join(out_dir, f"{base}_eval_{tag}.json")
    report_txt_path  = os.path.join(out_dir, f"{base}_eval_{tag}.txt")
    cm_csv_path      = os.path.join(out_dir, f"{base}_confusion_matrix_{tag}.csv")
    perclass_csv     = os.path.join(out_dir, f"{base}_per_class_{tag}.csv")
    mis_csv_path     = os.path.join(out_dir, f"{base}_misclassified_{tag}.csv")

    summary = {
        "predictions_file": pred_csv,
        "model_key": df["model_key"].iloc[0] if "model_key" in df.columns and df["model_key"].nunique()==1 else None,
        "model_name": df["model_name"].iloc[0] if "model_name" in df.columns and df["model_name"].nunique()==1 else None,
        "method": df["method"].iloc[0] if "method" in df.columns and df["method"].nunique()==1 else None,
        "total_samples": int(len(df)),
        "known_labels": ordered_ids,
        "metrics": {
            "accuracy": round(acc, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_micro": round(f1_micro, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
        "support_per_label": per_class_df.set_index("label_id")["support"].to_dict() if not per_class_df.empty else {},
    }

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "classification_report": report}, f, indent=2)

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("=== Overall ===\n")
        f.write(json.dumps(summary["metrics"], indent=2))
        f.write("\n\n=== Detailed classification report (IDs) ===\n")
        f.write(report_txt)

    cm_df.to_csv(cm_csv_path)
    if not per_class_df.empty:
        per_class_df.to_csv(perclass_csv, index=False)
    mis_out.to_csv(mis_csv_path, index=False)

    print(f"✅ Saved:\n- {report_json_path}\n- {report_txt_path}\n- {cm_csv_path}\n- {perclass_csv}\n- {mis_csv_path}")

    # Optional timings summary
    if timings_csv and os.path.exists(timings_csv):
        tdf = pd.read_csv(timings_csv)
        if {"model_key", "latency_ms"}.issubset(tdf.columns):
            grp = tdf.groupby(["model_key","method"])["latency_ms"].agg(
                n_calls="count", latency_ms_mean="mean", latency_ms_std="std",
                latency_ms_min="min", latency_ms_max="max"
            ).reset_index()
            timing_csv = os.path.join(out_dir, f"{base}_timing_stats_{tag}.csv")
            grp.to_csv(timing_csv, index=False)

            timing_json = os.path.join(out_dir, f"{base}_timing_summary_{tag}.json")
            with open(timing_json, "w", encoding="utf-8") as f:
                json.dump({"predictions_file": pred_csv, "timings_file": timings_csv,
                           "per_model_method": grp.to_dict(orient="records")}, f, indent=2)
            print(f"⏱  Timing stats saved:\n- {timing_csv}\n- {timing_json}")
        else:
            print("⏱  Timings CSV provided but missing required columns: 'model_key', 'latency_ms' (and ideally 'method').")

def main():
    ap = argparse.ArgumentParser(description="Evaluate RT ticket classification outputs (model+method aware).")
    ap.add_argument("--pred", required=True, help="Path to predictions CSV.")
    ap.add_argument("--config", default="config.json", help="Path to config.json.")
    ap.add_argument("--outdir", default="outputs", help="Directory for artifacts.")
    ap.add_argument("--timings", default=None, help="(Optional) Path to timings CSV.")
    args = ap.parse_args()
    evaluate(args.pred, args.config, args.outdir, args.timings)

if __name__ == "__main__":
    main()
