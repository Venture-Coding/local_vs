"""Find sibling/neighbour codes for every gold target — run once."""
import pandas as pd, json
from pathlib import Path

ROOT   = Path(__file__).resolve().parent.parent
master = pd.read_csv(ROOT / "data" / "anzsic_master.csv")

def to_numeric(raw):
    raw = str(raw).strip()
    if len(raw) >= 8 and raw[0].isalpha() and "_" in raw:
        parts = raw.split("_")
        return parts[0][1:] + parts[1]
    return None

master["numeric"] = master["anzsic_code"].apply(to_numeric)

targets = [
    "942901","412101","324304","321202","329112","281109","729104",
    "117101","117203","671223","671227","671234","015101","052910",
    "052907","421309","423209","440006","440013","440014",
    "663916","663933","663907","900226","323203",
]

results = {}
for t in targets:
    class4 = t[:4]
    same_class = master[master["numeric"].fillna("").str.startswith(class4)]
    results[t] = same_class[[
        "numeric","anzsic_desc","class_code","class_desc","group_code","group_desc","division_desc"
    ]].to_dict("records")

out = Path(__file__).resolve().parent.parent / "training_data" / "_neighbours.json"
out.write_text(json.dumps(results, indent=2))
print("Written to", out)
