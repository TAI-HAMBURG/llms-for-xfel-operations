import os
import re
import json
import argparse
import datetime as dt
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Union

import pandas as pd
from tqdm import tqdm

REPORT_DIR_DEFAULT = "outputs"
LETTER = r"[^\W\d_]"
GAP = r"(?:[^\w]|_|\[[^\]]+\]){0,10}"  # allow junk gaps between letters


# ---------- Name parsing & variant generation ----------

def split_canonical(canonical: str) -> Tuple[str, List[str]]:
    s = canonical.strip()
    if "," in s:
        last, rest = s.split(",", 1)
        parts = [p for p in rest.strip().split() if p]
        return last.strip(), parts
    parts = [p for p in s.split() if p]
    if not parts:
        return "", []
    last = parts[-1]
    first_parts = parts[:-1]
    return last.strip(), first_parts

def hyphen_space_alternatives(token: str) -> List[str]:
    alts = {token}
    if "-" in token:
        alts.add(token.replace("-", " "))
    if " " in token:
        alts.add(token.replace(" ", "-"))
    return list(alts)

def initial_of(token: str) -> str:
    return token[0] if token else ""

def esc(x: str) -> str:
    return re.escape(x)

def build_variants_full_forms(canonical: str) -> List[str]:
    last, first_parts = split_canonical(canonical)
    if not last or not first_parts:
        return [canonical]

    last_alts = hyphen_space_alternatives(last)
    first_alts_list = [hyphen_space_alternatives(fp) for fp in first_parts]

    full_first_names: List[str] = []
    def expand(parts_alts: List[List[str]], idx=0, acc: List[str]=None):
        if acc is None: acc = []
        if idx == len(parts_alts):
            full_first_names.append(" ".join(acc))
            return
        for alt in parts_alts[idx]:
            expand(parts_alts, idx + 1, acc + [alt])
    expand(first_alts_list)

    first_initial = initial_of(first_parts[0])
    variants: List[str] = []

    for l in last_alts:
        for ffull in full_first_names:
            variants.append(f"{l}, {ffull}")
            variants.append(f"{l},{ffull}")

    for l in last_alts:
        for ffull in full_first_names:
            variants.append(f"{ffull} {l}")

    if first_initial:
        for l in last_alts:
            variants.append(f"{first_initial}. {l}")
            variants.append(f"{first_initial} {l}")
            variants.append(f"{l} {first_initial}.")
            variants.append(f"{l} {first_initial}")

    seen = set()
    out = []
    for v in variants:
        k = v.lower()
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out

def make_ultraflex_token_pattern(token: str) -> re.Pattern:
    letters = [re.escape(ch) for ch in token if ch.strip()]
    if not letters:
        return re.compile(rf"\b{re.escape(token)}\b", flags=re.IGNORECASE | re.UNICODE)
    inner = GAP.join(letters)
    pat = rf"(?<!{LETTER}){inner}(?!{LETTER})"
    return re.compile(pat, flags=re.IGNORECASE | re.UNICODE)

def make_ultraflex_concat_pattern(parts: List[str]) -> re.Pattern:
    joined = "".join(parts)
    letters = [re.escape(ch) for ch in joined if ch.strip()]
    if not letters:
        return re.compile(r"$a")  # never matches
    inner = GAP.join(letters)
    pat = rf"(?<!{LETTER}){inner}(?!{LETTER})"
    return re.compile(pat, flags=re.IGNORECASE | re.UNICODE)

def compile_patterns_for_person(name: str) -> Tuple[List[re.Pattern], List[re.Pattern]]:
    """
    Return (strong_patterns, lone_token_patterns).
    """
    # full-form strong variants
    strong_variants = build_variants_full_forms(name)
    strong_patterns: List[re.Pattern] = []
    for v in strong_variants:
        v_ws = re.sub(r"\s+", r"\\s+", esc(v))
        pat = rf"\b{v_ws}\b"
        strong_patterns.append(re.compile(pat, flags=re.IGNORECASE | re.UNICODE))

    last, first_parts = split_canonical(name)

    # ultra-flex single tokens
    if first_parts:
        strong_patterns.append(make_ultraflex_token_pattern(first_parts[0]))
    if last:
        strong_patterns.append(make_ultraflex_token_pattern(last))

    # ultra-flex concatenations (LAST+FIRST, FIRST+LAST)
    if last and first_parts:
        first_full = " ".join(first_parts)
        strong_patterns.append(make_ultraflex_concat_pattern([last, first_full]))
        strong_patterns.append(make_ultraflex_concat_pattern([first_full, last]))

    # Prefer longer first
    strong_patterns.sort(key=lambda p: len(p.pattern), reverse=True)

    # Lone-token strict word matches
    lone_patterns: List[re.Pattern] = []
    if last:
        for last_alt in hyphen_space_alternatives(last):
            lone_patterns.append(re.compile(rf"\b{esc(last_alt)}\b", flags=re.IGNORECASE | re.UNICODE))
    if first_parts:
        for fp in first_parts:
            for first_alt in hyphen_space_alternatives(fp):
                lone_patterns.append(re.compile(rf"\b{esc(first_alt)}\b", flags=re.IGNORECASE | re.UNICODE))

    return strong_patterns, lone_patterns


# ---------- File helpers ----------

def iter_files(input_path: Path, globs: List[str]) -> Iterable[Path]:
    if input_path.is_file():
        yield input_path
        return
    if not globs:
        globs = ["*"]
    for g in globs:
        for p in input_path.rglob(g.strip()):
            if p.is_file():
                yield p


# ---------- Anonymization core ----------

def anonymize_text(content: str,
                   people_compiled: List[Tuple[str, List[re.Pattern], List[re.Pattern]]]
                   ) -> Tuple[str, Dict[str, int]]:
    """
    people_compiled: list of (replacement_label, strong_patterns, lone_patterns)
    If all names share one replacement (e.g. "[PERSON]"), each tuple's first
    element will be that same label.
    """
    counts: Dict[str, int] = {}
    text = content

    for pid, strong, _ in people_compiled:
        replaced = 0
        for pat in strong:
            text, n = pat.subn(pid, text)
            replaced += n
        if replaced:
            counts[pid] = counts.get(pid, 0) + replaced

    for pid, _, lone in people_compiled:
        replaced = 0
        for pat in lone:
            text, n = pat.subn(pid, text)
            replaced += n
        if replaced:
            counts[pid] = counts.get(pid, 0) + replaced

    return text, counts


# ---------- CSV path with row-level progress ----------

CSV_DEFAULT_TEXT_COLUMNS = [
    "Subject", "History"
]

def process_single_csv(csv_path: Path,
                       out_dir: Path,
                       suffix: str,
                       people_compiled: List[Tuple[str, List[re.Pattern], List[re.Pattern]]],
                       people_ids_in_order: List[str]) -> Dict[str, int]:
    """
    Process a CSV row-by-row with a visible tqdm progress bar over ROWS.
    We anonymize all string columns (dtype=str), plus any in CSV_DEFAULT_TEXT_COLUMNS.
    Returns totals per replacement label for the report.
    """
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    text_cols = set(df.columns)  # with dtype=str, all are strings
    for c in CSV_DEFAULT_TEXT_COLUMNS:
        if c in df.columns:
            text_cols.add(c)
    text_cols = list(text_cols)

    totals: Dict[str, int] = {pid: 0 for pid in people_ids_in_order}

    for i in tqdm(range(len(df)), desc="Rows", unit="row"):
        row = df.iloc[i]
        for col in text_cols:
            val = row[col]
            if not val:
                continue
            new_val, counts = anonymize_text(val, people_compiled)
            if counts:
                for pid, n in counts.items():
                    totals[pid] = totals.get(pid, 0) + n
                df.iat[i, df.columns.get_loc(col)] = new_val

    out_dir.mkdir(parents=True, exist_ok=True)
    stem, ext = csv_path.stem, csv_path.suffix
    out_name = f"{stem}{suffix}{ext}" if suffix else f"{stem}{ext}"
    (out_dir / out_name).write_text(df.to_csv(index=False), encoding="utf-8")

    return totals


# ---------- Names loader (NEW) ----------

def load_names_and_labels(names_json_path: Path) -> Tuple[List[Tuple[str, List[re.Pattern], List[re.Pattern]]], List[str]]:
    """
    Supports two formats:

    1) New compact format:
       {
         "people": ["Full Name 1", "Full Name 2", "..."],
         "replace_with": "[PERSON]"   # optional, defaults to "[PERSON]"
       }

    2) Legacy format:
       {
         "people": [
           {"id":"PERSON_0001", "name":"Full Name 1"},
           {"id":"PERSON_0002", "name":"Full Name 2"}
         ]
       }
       (Each id used as replacement token.)

    Returns:
      people_compiled: list of (replacement_label, strong_patterns, lone_patterns)
      people_ids_in_order: list of labels to keep columns ordered in the report
    """
    with open(names_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    people_field = data.get("people", [])
    if not people_field:
        raise SystemExit("No 'people' found in JSON.")

    # Detect compact vs legacy
    compact = all(isinstance(x, str) for x in people_field)
    people_compiled: List[Tuple[str, List[re.Pattern], List[re.Pattern]]] = []

    if compact:
        rep = data.get("replace_with", "[PERSON]")
        for name in people_field:
            strong, lone = compile_patterns_for_person(name)
            strong.sort(key=lambda p: len(p.pattern), reverse=True)
            people_compiled.append((rep, strong, lone))
        people_ids_in_order = [rep]  # single column in report
    else:
        # legacy list of dicts with id + name
        people_ids_in_order = []
        for p in people_field:
            pid = p.get("id")
            name = p.get("name")
            if not pid or not name:
                continue
            strong, lone = compile_patterns_for_person(name)
            strong.sort(key=lambda pr: len(pr.pattern), reverse=True)
            people_compiled.append((pid, strong, lone))
            people_ids_in_order.append(pid)

        # If nothing valid found
        if not people_compiled:
            raise SystemExit("No valid people entries (id+name) found in JSON.")

    return people_compiled, people_ids_in_order


# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(description="Anonymize person names using a provided JSON list (row-level for CSV).")
    ap.add_argument("--names", required=True, help="Path to people_names.json")
    ap.add_argument("--input", required=True, help="File or directory to process")
    ap.add_argument("--glob", default="*.csv,*.json,*.txt", help="Comma-separated patterns for files under a directory")
    ap.add_argument("--outdir", default=None, help="Output directory (defaults to outputs/anonymized)")
    ap.add_argument("--suffix", default="", help="Optional filename suffix to append before extension (e.g., .pass3)")
    ap.add_argument("--inplace", action="store_true", help="Edit files in place (CAUTION). Not used for CSV row-progress mode.")
    ap.add_argument("--dry-run", action="store_true", help="Do not write files; just report replacements")
    args = ap.parse_args()

    # NEW: unified loader
    people_compiled, people_ids_in_order = load_names_and_labels(Path(args.names))

    input_path = Path(args.input)

    # --- CSV single-file mode with row-level progress ---
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        if args.dry_run:
            totals = process_single_csv(
                csv_path=input_path,
                out_dir=Path(args.outdir or "outputs"),
                suffix=args.suffix,
                people_compiled=people_compiled,
                people_ids_in_order=people_ids_in_order
            )
            # Remove output written during dry-run
            out_path = Path(args.outdir or "outputs") / (
                f"{input_path.stem}{args.suffix}{input_path.suffix}" if args.suffix else input_path.name
            )
            if out_path.exists():
                out_path.unlink()
        else:
            totals = process_single_csv(
                csv_path=input_path,
                out_dir=Path(args.outdir or "outputs"),
                suffix=args.suffix,
                people_compiled=people_compiled,
                people_ids_in_order=people_ids_in_order
            )

        # Report
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = Path(REPORT_DIR_DEFAULT)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"anonymization_report_{ts}.csv"
        header = ["file", "replacements_total"] + people_ids_in_order
        total_repl = sum(totals.values())
        row = [str(input_path), str(total_repl)] + [str(totals.get(pid, 0)) for pid in people_ids_in_order]
        report_path.write_text(",".join(header) + "\n" + ",".join(row) + "\n", encoding="utf-8")
        print(f"✅ Report written to {report_path}")
        print(f"✅ Processed 1 file (CSV rows shown above).")
        return

    # --- Fallback: file/directory mode ---
    globs = [g.strip() for g in args.glob.split(",")] if args.glob else []
    files = list(iter_files(input_path, globs))
    out_root = None
    if not args.inplace:
        out_root = Path(args.outdir or "outputs/anonymized")
        out_root.mkdir(parents=True, exist_ok=True)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_rows = []

    for f in tqdm(files, desc="Files", unit="file"):
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
        new_text, counts = anonymize_text(text, people_compiled)
        total_repl = sum(counts.values())
        report_rows.append({
            "file": str(f),
            "replacements_total": int(total_repl),
            **{pid: counts.get(pid, 0) for pid in people_ids_in_order}
        })
        if args.dry_run:
            continue
        if args.inplace:
            f.write_text(new_text, encoding="utf-8")
        else:
            dest = (out_root / f.name) if input_path.is_file() else (out_root / f.relative_to(input_path))
            dest.parent.mkdir(parents=True, exist_ok=True)
            if args.suffix:
                dest = dest.with_name(dest.stem + args.suffix + dest.suffix)
            dest.write_text(new_text, encoding="utf-8")

    if not args.dry_run:
        report_dir = Path(REPORT_DIR_DEFAULT)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"anonymization_report_{ts}.csv"
        header = ["file", "replacements_total"] + people_ids_in_order
        lines = [",".join(header)]
        for row in report_rows:
            line = [row.get("file",""), str(row.get("replacements_total",0))]
            for pid in people_ids_in_order:
                line.append(str(row.get(pid, 0)))
            lines.append(",".join(line))
        report_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"✅ Report written to {report_path}")
    print(f"✅ Processed {len(files)} file(s).")

if __name__ == "__main__":
    main()
