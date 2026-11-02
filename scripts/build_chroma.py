from pathlib import Path

import chromadb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS = ROOT / "data" / "embeddings"
CHROMA_DIR = ROOT / "indexes" / "chroma"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(PROCESSED / "corpus.csv").fillna("")
vecs = np.load(EMBEDDINGS / "plip_image_embeddings.npy")
order = pd.read_csv(EMBEDDINGS / "plip_image_index.csv")
assert (order["image_id"].values == corpus["image_id"].values).all(), "embeddings are out of order"

is_train = (corpus["split"] == "train").values
rows = corpus[is_train].reset_index(drop=True)
vectors = vecs[is_train]

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
try:
    client.delete_collection("pathvqa_train")
except Exception:
    pass  # first run: nothing to delete
collection = client.create_collection(
    name="pathvqa_train",
    configuration={"hnsw": {"space": "cosine"}},
)

BATCH = 500
for start in range(0, len(rows), BATCH):
    part = rows.iloc[start:start + BATCH]
    metadatas = []
    for r in part.itertuples():
        meta = {"tags": r.tags, "location": r.location, "from_tags": int(r.from_tags)}
        metadatas.append({k: v for k, v in meta.items() if v != ""})
    collection.add(
        ids=part["image_id"].tolist(),
        embeddings=vectors[start:start + BATCH].tolist(),
        documents=part["description"].tolist(),
        metadatas=metadatas,
    )
print("stored:", collection.count())

# check 1: Chroma's top-10 against exact search, for all validation and test images
xq = vecs[~is_train]
exact_top = np.argsort(-(xq @ vectors.T), axis=1)[:, :10]
exact_ids = rows["image_id"].values[exact_top]

found = []
for start in range(0, len(xq), 200):
    res = collection.query(query_embeddings=xq[start:start + 200].tolist(), n_results=10, include=["distances"])
    found.extend(res["ids"])
recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, exact_ids)])
print("chroma recall@10 vs exact search:", round(float(recall), 4))

# check 2: metadata filter
filled = collection.get(where={"from_tags": 1})
print("train images filled from tags (expect 98):", len(filled["ids"]))