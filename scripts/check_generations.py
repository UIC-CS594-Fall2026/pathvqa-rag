import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for run in (sys.argv[1:] or ("text_only", "vlm")):
    d = pd.read_csv(ROOT / "data" / "outputs" / f"{run}_generations.csv")
    out = d["output"].fillna("")
    d["words"] = out.str.split().str.len()
    d["negation"] = out.str.contains(r"\b(?:not|no|without)\b", case=False, regex=True)
    print(run, "| rows:", len(d), "| images:", d["image_id"].nunique(), "| empty:", int((out == "").sum()))
    print(d.groupby("condition")[["words", "negation"]].mean().round(2).to_string(), "\n")
    print("longest output (words):", d.groupby("condition")["words"].max().to_dict(), "\n")