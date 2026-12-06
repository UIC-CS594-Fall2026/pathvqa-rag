import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = 2000
rng = np.random.default_rng(0)

for run in (sys.argv[1:] or ["text_only_tags", "vlm_tags"]):
    d = pd.read_csv(ROOT / "data" / "outputs" / f"{run}_scored.csv")
    d = d[d["closed"]].copy()
    d["gain"] = d["correct"].astype(int) - (d["ans"] == "yes").astype(int)  
    for name, sub in [("ALL", d), ("CLEAN", d[d["clean"]])]:
        s = sub.pivot_table(index="image_id", columns="condition", values="gain", aggfunc="sum", fill_value=0)
        n = sub.pivot_table(index="image_id", columns="condition", values="gain", aggfunc="count", fill_value=0)
        idx = rng.integers(0, len(s), size=(B, len(s)))
        diff = s.to_numpy()[idx].sum(1) / n.to_numpy()[idx].sum(1)
        print(f"\n{run} | {name} | yes/no accuracy minus always-yes")
        for i, c in enumerate(s.columns):
            lo, hi = np.percentile(diff[:, i], [2.5, 97.5])
            print(f"  {c:8s} {s[c].sum() / n[c].sum():+.3f} [{lo:+.3f}, {hi:+.3f}]", "clear" if lo > 0 or hi < 0 else "")