from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
COND = "k3"


def prepare(scored, gens):
    d = scored[(scored["condition"] == COND) & ~scored["closed"] & scored["clean"]]
    return d.merge(gens[["image_id", "condition", "output"]], on=["image_id", "condition"])


t = prepare(pd.read_csv(OUT / "text_only_scored.csv"), pd.read_csv(OUT / "text_only_generations.csv"))
v = prepare(pd.read_csv(OUT / "vlm_scored.csv"), pd.read_csv(OUT / "vlm_generations.csv"))
m = t.merge(v, on="qid", suffixes=("_text", "_vlm"))
m["gain"] = m["f1_vlm"] - m["f1_text"]

for title, rows in (("VLM BETTER", m.nlargest(5, "gain")), ("TEXT-ONLY BETTER", m.nsmallest(5, "gain"))):
    print("=====", title)
    for _, r in rows.iterrows():
        print(f"Q: {r['question_text']}\n  correct: {r['ans_text']}")
        print(f"  text-only description: {r['output_text']}")
        print(f"  text-only answer ({r['f1_text']:.2f}): {r['pred_text']}")
        print(f"  VLM description: {r['output_vlm']}")
        print(f"  VLM answer ({r['f1_vlm']:.2f}): {r['pred_vlm']}\n")