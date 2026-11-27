from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["none", "random5", "k1", "k3", "k5", "k10", "oracle"]
B = 2000
rng = np.random.default_rng(0)
d = pd.read_csv(ROOT / "data" / "outputs" / "text_only_scored.csv")


def run(df):
    images = sorted(df["image_id"].unique())
    closed, opened = df[df["closed"]], df[~df["closed"]]

    def per_image(sub, col, how):
        t = sub.pivot_table(index="image_id", columns="condition", values=col, aggfunc=how, fill_value=0)
        return t.reindex(index=images, columns=ORDER, fill_value=0).to_numpy()

    corr, n_c = per_image(closed, "correct", "sum"), per_image(closed, "correct", "count")
    f1, n_o = per_image(opened, "f1", "sum"), per_image(opened, "f1", "count")
    yes = closed[closed["condition"] == "none"].assign(y=lambda x: (x["ans"] == "yes").astype(int))
    yes = yes.groupby("image_id")["y"].sum().reindex(images, fill_value=0).to_numpy()

    idx = rng.integers(0, len(images), size=(B, len(images)))  # resample whole images
    acc = corr[idx].sum(1) / n_c[idx].sum(1)
    f1m = f1[idx].sum(1) / n_o[idx].sum(1)
    yes_acc = yes[idx].sum(1) / n_c[idx][:, :, 0].sum(1)
    c = {k: i for i, k in enumerate(ORDER)}

    rows = {}
    for k in ["k1", "k3", "k5", "k10"]:
        rows[f"yes/no {k} - random5"] = acc[:, c[k]] - acc[:, c["random5"]]
        rows[f"yes/no {k} - always-yes"] = acc[:, c[k]] - yes_acc
        rows[f"open F1 {k} - random5"] = f1m[:, c[k]] - f1m[:, c["random5"]]
    rows["yes/no k10 - k1"] = acc[:, c["k10"]] - acc[:, c["k1"]]
    rows["open F1 k10 - k1"] = f1m[:, c["k10"]] - f1m[:, c["k1"]]

    out = pd.DataFrame({n: [v.mean(), *np.percentile(v, [2.5, 97.5])] for n, v in rows.items()},
                       index=["diff", "low", "high"]).T
    out["clear"] = (out["low"] > 0) | (out["high"] < 0)
    return out.round(3)


print("ALL IMAGES\n", run(d).to_string())
print("\nCLEAN IMAGES ONLY\n", run(d[d["clean"]]).to_string())