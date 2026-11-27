from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["none", "random5", "k1", "k3", "k5", "k10"]
B = 2000
rng = np.random.default_rng(0)
t = pd.read_csv(ROOT / "data" / "outputs" / "text_only_scored.csv")
v = pd.read_csv(ROOT / "data" / "outputs" / "vlm_scored.csv")


def per_image(df, images, closed):
    sub = df[df["closed"] == closed]
    col = "correct" if closed else "f1"
    s = sub.pivot_table(index="image_id", columns="condition", values=col, aggfunc="sum", fill_value=0)
    n = sub.pivot_table(index="image_id", columns="condition", values=col, aggfunc="count", fill_value=0)
    return (s.reindex(index=images, columns=CONDS, fill_value=0).to_numpy(),
            n.reindex(index=images, columns=CONDS, fill_value=0).to_numpy())


def run(clean_only):
    tt, vv = (x[x["clean"]] if clean_only else x for x in (t, v))
    images = sorted(tt["image_id"].unique())
    idx = rng.integers(0, len(images), size=(B, len(images)))  # same image draws for both runs
    rows = {}
    for closed, name in ((True, "yes/no acc"), (False, "open F1")):
        (ts, tn), (vs, vn) = per_image(tt, images, closed), per_image(vv, images, closed)
        diff = vs[idx].sum(1) / vn[idx].sum(1) - ts[idx].sum(1) / tn[idx].sum(1)
        for i, c in enumerate(CONDS):
            rows[(name, c)] = [diff[:, i].mean(), *np.percentile(diff[:, i], [2.5, 97.5])]
    out = pd.DataFrame(rows, index=["diff", "low", "high"]).T
    out["clear"] = (out["low"] > 0) | (out["high"] < 0)
    return out.round(3)


print("VLM minus text-only (positive = VLM better)")
print("\nALL IMAGES\n", run(False).to_string())
print("\nCLEAN IMAGES ONLY\n", run(True).to_string())