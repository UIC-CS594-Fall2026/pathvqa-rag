import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("text_only", "text_only_tags")
CONDS = ["random5", "k3", "k10"]
B = 2000
rng = np.random.default_rng(0)
old = pd.read_csv(ROOT / "data" / "outputs" / f"{OLD}_scored.csv")
new = pd.read_csv(ROOT / "data" / "outputs" / f"{NEW}_scored.csv")


def per_image(df, images, closed):
    sub = df[df["closed"] == closed]
    col = "correct" if closed else "f1"
    s = sub.pivot_table(index="image_id", columns="condition", values=col, aggfunc="sum", fill_value=0)
    n = sub.pivot_table(index="image_id", columns="condition", values=col, aggfunc="count", fill_value=0)
    return (s.reindex(index=images, columns=CONDS, fill_value=0).to_numpy(),
            n.reindex(index=images, columns=CONDS, fill_value=0).to_numpy())


def run(keep):
    o, n = old[keep(old)], new[keep(new)]
    images = sorted(o["image_id"].unique())
    idx = rng.integers(0, len(images), size=(B, len(images)))  # same image draws for both versions
    rows = {}
    for closed, name in ((True, "yes/no acc"), (False, "open F1")):
        (os_, on), (ns, nn) = per_image(o, images, closed), per_image(n, images, closed)
        diff = ns[idx].sum(1) / nn[idx].sum(1) - os_[idx].sum(1) / on[idx].sum(1)
        for i, c in enumerate(CONDS):
            rows[(name, c)] = [diff[:, i].mean(), *np.percentile(diff[:, i], [2.5, 97.5])]
    out = pd.DataFrame(rows, index=["diff", "low", "high"]).T
    out["clear"] = (out["low"] > 0) | (out["high"] < 0)
    return out.round(3)


print(NEW, "minus", OLD, "(positive = new version better)")
for name, keep in [("ALL IMAGES", lambda d: d["image_id"].notna()), ("CLEAN IMAGES ONLY", lambda d: d["clean"]),
                   ("LABEL-TYPE QUESTIONS", lambda d: d["is_label"]), ("FINDING-TYPE QUESTIONS", lambda d: ~d["is_label"])]:
    print("\n" + name + "\n", run(keep).to_string())