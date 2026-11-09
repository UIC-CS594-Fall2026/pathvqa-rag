import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from datasets import load_dataset

from src.embed import embed_images, load_plip

PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS = ROOT / "data" / "embeddings"
EMBEDDINGS.mkdir(parents=True, exist_ok=True)
BATCH = 32
MODEL = sys.argv[1] if len(sys.argv) > 1 else "vinid/plip"
TAG = sys.argv[2] if len(sys.argv) > 2 else "plip"

corpus = pd.read_csv(PROCESSED / "corpus.csv")
img_map = pd.read_csv(PROCESSED / "image_map.csv")

# one dataset row per unique image, so we know which picture to load
first_row = img_map.drop_duplicates(["split", "image_id"])[["split", "image_id", "row"]]
corpus = corpus.merge(first_row, on=["split", "image_id"], how="left")
assert corpus["row"].notna().all(), "some corpus images are missing from image_map.csv"

ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=str(ROOT / "data" / "raw"))
model, processor = load_plip(MODEL)

chunks = []
for start in range(0, len(corpus), BATCH):
    part = corpus.iloc[start:start + BATCH]
    images = [ds[s][int(r)]["image"].convert("RGB") for s, r in zip(part["split"], part["row"])]
    chunks.append(embed_images(model, processor, images))
    if (start // BATCH) % 20 == 0:
        print(start + len(part), "/", len(corpus))

vectors = np.concatenate(chunks)
np.save(EMBEDDINGS / ("%s_image_embeddings.npy" % TAG), vectors)
corpus[["split", "image_id"]].to_csv(EMBEDDINGS / ("%s_image_index.csv" % TAG), index=False)

print("saved:", vectors.shape)
print("first norms (should be ~1.0):", np.linalg.norm(vectors[:3], axis=1))