import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"

scored = pd.read_csv(OUT / "text_only_scored.csv")
gens = pd.read_csv(OUT / "text_only_generations.csv")[["image_id", "condition", "prompt", "output"]]
d = scored[~scored["closed"] & scored["condition"].isin(["k1", "k3", "k5", "k10"])].merge(
    gens, on=["image_id", "condition"]
)


def tokens(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return [t for t in s.split() if t not in ("a", "an", "the")]


def recall_in(text, gold):
    g = Counter(tokens(gold))
    hit = sum((g & Counter(tokens(text))).values())
    return hit / sum(g.values()) if g else 0.0


neighbours = d["prompt"].map(lambda p: " ".join(re.findall(r"^\d+\) (.*)$", p, flags=re.M)))
d["in neighbours"] = [recall_in(t, g) for t, g in zip(neighbours, d["ans"])]
d["in description"] = [recall_in(t, g) for t, g in zip(d["output"], d["ans"])]
d["in answer"] = d["recall"]
d["fully in neighbours"] = d["in neighbours"] == 1

cols = ["in neighbours", "in description", "in answer", "fully in neighbours"]
for name, sub in [("ALL", d), ("CLEAN", d[d["clean"]])]:
    print(name, "- open questions per condition:", len(sub) // 4)
    print(sub.groupby("condition")[cols].mean().reindex(["k1", "k3", "k5", "k10"]).round(3).to_string(), "\n")