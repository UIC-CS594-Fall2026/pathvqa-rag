import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.corpus import load_qa

PROCESSED = ROOT / "data" / "processed"

subset = pd.read_csv(PROCESSED / "test_subset.csv")
qa = load_qa().merge(subset[["split", "image_id", "clean"]], on=["split", "image_id"])  # the 150 images only
qa["closed"] = qa["ans"].isin(["yes", "no"])
qa["is_label"] = qa["q_clean"].str.contains(r"^is .+ present$|^what is present$|^where (?:is this|does this)", regex=True)

# up to 2 yes/no and 2 open questions per image, chosen at random with a fixed seed
picked = qa.sample(frac=1, random_state=0).groupby(["image_id", "closed"]).head(2)
picked = picked[["split", "image_id", "clean", "question", "ans", "closed", "is_label"]]
picked.to_csv(PROCESSED / "question_set.csv", index=False)

print("questions:", len(picked), "| images:", picked["image_id"].nunique())
print("yes/no:", int(picked["closed"].sum()), "| open:", int((~picked["closed"]).sum()))
print("label-type:", int(picked["is_label"].sum()), "| finding-type:", int((~picked["is_label"]).sum()))
print("share of 'yes' among yes/no:", round((picked.loc[picked["closed"], "ans"] == "yes").mean(), 3))