import argparse
import subprocess
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(
        description="Batch-run rt_ticket_classifier.py for multiple models/methods."
    )
    ap.add_argument("--script", default="rt_ticket_classifier.py",
                    help="Path to classifier script (default: rt_ticket_classifier.py)")
    ap.add_argument("--python", default=sys.executable,
                    help="Python executable to use (default: current interpreter)")
    ap.add_argument("--config", default="config.json",
                    help="Path to config.json")
    ap.add_argument("--csv", default=None,
                    help="Optional CSV path override (passed through as --csv)")
    ap.add_argument("--model-keys", required=True,
                    help="Comma-separated model keys (as in config.json), e.g. "
                         "'ollama_mistral_small,ollama_llama3,ollama_qwen3_30b,ollama_gpt_oss_120b'")
    ap.add_argument("--methods", default="zero",
                    help="Comma-separated methods to run: zero,few,chain_of_thought (default: zero)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit rows for quick run (passed through as --limit)")
    ap.add_argument("--max-history-chars", type=int, default=6000,
                    help="History truncation (passed through)")

    # NEW: variant passthroughs
    ap.add_argument("--variant-index", type=int, default=None,
                    help="Template index for classifier: 0=base, 1..N=variant k")
    ap.add_argument("--all-variants", action="store_true",
                    help="Run base + all variants in the classifier")

    args = ap.parse_args()

    script_path = Path(args.script)
    if not script_path.exists():
        sys.exit(f"Classifier script not found: {script_path}")

    model_keys = [m.strip() for m in args.model_keys.split(",") if m.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    print(f"🔁 Batch: {len(model_keys)} model(s) × {len(methods)} method(s)")
    if args.all_variants:
        print("🧪 Variant mode: ALL (base + all variants)")
    elif args.variant_index is not None:
        print(f"🧪 Variant mode: SINGLE (index={args.variant_index})")
    else:
        print("🧪 Variant mode: BASE only")

    failures = []

    for mk in model_keys:
        for method in methods:
            cmd = [
                args.python, str(script_path),
                "--config", args.config,
                "--model-key", mk,
                "--method", method,
                "--max-history-chars", str(args.max_history_chars),
            ]
            if args.limit is not None:
                cmd += ["--limit", str(args.limit)]
            if args.csv:
                cmd += ["--csv", args.csv]
            # NEW: pass variant flags through
            if args.all_variants:
                cmd += ["--all-variants"]
            if args.variant_index is not None:
                cmd += ["--variant-index", str(args.variant_index)]

            print("\n▶️", " ".join(cmd))
            r = subprocess.run(cmd)
            if r.returncode != 0:
                failures.append((mk, method, r.returncode))
                print(f"❌ Failed: model={mk} method={method} (exit {r.returncode})")
            else:
                print(f"✅ Done: model={mk} method={method}")

    if failures:
        print("\n⚠️ Some runs failed:")
        for mk, method, code in failures:
            print(f"  - {mk} / {method} -> exit {code}")
        sys.exit(1)

    print("\n🎉 All batch runs completed successfully.")

if __name__ == "__main__":
    main()


# python batch_rt_ticket_classifier.py \                                                            
#   --script rt_ticket_classifier.py \
#   --python .venv/bin/python \
#   --config config.json \
#   --model-keys ollama_mistral_small,ollama_llama3,ollama_qwen3_30b,ollama_gpt_oss_120b \
#   --methods zero \
#   --all-variants \
#   --limit 10 \
#   --csv anonymization/outputs/anonymized_rt_tickets.pass3.csv