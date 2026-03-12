import pandas as pd
import json

# --- File names ---
CSV_FILE = "dataset.csv"
HISTORY_FILE = "tickets_history.json"
OUTPUT_FILE = "cleaned_rt_tickets.csv"

# --- Step 1: Load CSV ---
df = pd.read_csv(CSV_FILE)

# --- Step 2: Filter only rows with ground truth label ---
df = df[df["Normalized Issue Category"].notna()].copy()

# --- Step 3: Load ticket histories ---
with open(HISTORY_FILE, "r", encoding="utf-8") as f:
    histories = json.load(f)

# --- Step 4: Keep only rows that have history ---
df = df[df["id"].astype(str).isin(histories.keys())].copy()

# --- Step 5: Attach history text ---
def merge_history(ticket_id):
    ticket_id = str(ticket_id)
    if ticket_id in histories:
        return "\n\n".join(histories[ticket_id])
    return None

df["History"] = df["id"].apply(merge_history)

# --- Step 6: Save cleaned dataset ---
df.to_csv(OUTPUT_FILE, index=False)

print(f"✅ Cleaned dataset saved to {OUTPUT_FILE}")
print(f"Remaining entries: {len(df)}")
