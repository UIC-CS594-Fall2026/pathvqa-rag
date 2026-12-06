import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "text_only"
q = pd.read_csv(ROOT / "data" / "processed" / "question_set.csv")
a = pd.read_csv(ROOT / "data" / "outputs" / f"{RUN}_answers.csv").fillna("")
ORDER = [c for c in ["none", "random5", "k1", "k3", "k5", "k10", "oracle"] if c in set(a["condition"])]
print("answers:", len(a), "(expected", len(q) * len(ORDER), ")")
d = a.merge(q.drop(columns=["image_id"]), left_on="qid", right_index=True)


def tokens(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return [t for t in s.split() if t not in ("a", "an", "the")]


def yes_no(s):
    w = tokens(s)
    return w[0] if w and w[0] in ("yes", "no") else None


def f1_recall(pred, gold):
    p, g = tokens(pred), tokens(gold)
    hit = sum((Counter(p) & Counter(g)).values())
    if hit == 0:
        return 0.0, 0.0
    prec, rec = hit / len(p), hit / len(g)
    return 2 * prec * rec / (prec + rec), rec


d["parsed"] = d["pred"].map(yes_no).notna()
d["correct"] = d["pred"].map(yes_no) == d["ans"]
d[["f1", "recall"]] = d.apply(lambda r: f1_recall(r["pred"], r["ans"]), axis=1, result_type="expand")
d.to_csv(ROOT / "data" / "outputs" / f"{RUN}_scored.csv", index=False)

def table(df):
    closed, opened = df[df["closed"]], df[~df["closed"]]
    return pd.DataFrame({
        "yes/no acc": closed.groupby("condition")["correct"].mean(),
        "open F1": opened.groupby("condition")["f1"].mean(),
        "open recall": opened.groupby("condition")["recall"].mean(),
    }).reindex(ORDER).round(3)


for name, sub in [("ALL", d), ("CLEAN IMAGES ONLY", d[d["clean"]]),
                  ("LABEL-TYPE", d[d["is_label"]]), ("FINDING-TYPE", d[~d["is_label"]])]:
    print("\n" + name)
    print(table(sub).to_string())

yes = q[q["closed"]]
print("\nalways-yes accuracy: all", round((yes["ans"] == "yes").mean(), 3),
      "| clean", round((yes.loc[yes["clean"], "ans"] == "yes").mean(), 3))
print("yes/no answers that were not yes or no:")
print((1 - d[d["closed"]].groupby("condition")["parsed"].mean()).reindex(ORDER).round(3).to_string())