from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
N, SEED = 150, 0

corpus = pd.read_csv(PROCESSED / "corpus.csv")
flags = pd.read_csv(PROCESSED / "leakage_flags.csv")
print("flag rows per split:\n", flags["split"].value_counts().to_string())

test = corpus[corpus["split"] == "test"].merge(
    flags[["split", "image_id", "any_identical"]], on=["split", "image_id"], how="left"
)
print("test images in corpus:", len(test), "| without a flag:", int(test["any_identical"].isna().sum()))
test = test.dropna(subset=["any_identical"])

pick = test.sample(N, random_state=SEED)[["split", "image_id"]].copy()
pick["clean"] = ~test.loc[pick.index, "any_identical"].astype(bool)
pick.to_csv(PROCESSED / "test_subset.csv", index=False)

print("picked:", len(pick), "| clean:", int(pick["clean"].sum()), "| not clean:", int((~pick["clean"]).sum()))