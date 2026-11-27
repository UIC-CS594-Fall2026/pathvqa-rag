from pathlib import Path

import faiss
import numpy as np
import ollama
import pandas as pd
import io

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3-vl:4b-instruct"


def load_store():
    vecs = np.load(ROOT / "data" / "embeddings" / "plip_image_embeddings.npy")
    meta = pd.read_csv(ROOT / "data" / "embeddings" / "plip_image_index.csv").merge(
        pd.read_csv(ROOT / "data" / "processed" / "corpus.csv"), on=["split", "image_id"], how="left"
    )
    is_train = (meta["split"] == "train").to_numpy()
    index = faiss.IndexFlatIP(vecs.shape[1])  # exact search over train images only
    index.add(vecs[is_train])
    return vecs, meta, meta[is_train].reset_index(drop=True), index


def neighbours(store, split, image_id, k):
    vecs, meta, train, index = store
    row = meta.index[(meta["split"] == split) & (meta["image_id"] == image_id)][0]
    _, ids = index.search(vecs[row:row + 1], k)
    return train.loc[ids[0], "description"].tolist()


def random_neighbours(store, k, seed):
    return store[2]["description"].sample(k, random_state=seed).tolist()


def build_prompt(descriptions):
    if not descriptions:
        return "Write one sentence describing a pathology image."
    cases = "\n".join(f"{i}) {d}" for i, d in enumerate(descriptions, 1))
    return (
        "These are descriptions of pathology images that look similar to a new image, "
        "listed from most to least similar:\n"
        f"{cases}\n"
        "Write one sentence describing the new image. Use only findings that appear in these "
        "descriptions. Prefer findings shared by several of them; if they disagree, rely on the "
        "first ones. Do not add any diagnosis or detail that is not listed."
    )


def generate(prompt, max_tokens=120, image=None):
    message = {"role": "user", "content": prompt}
    if image is not None:
        message["images"] = [image]
    reply = ollama.chat(
        model=MODEL,
        messages=[message],
        options={"temperature": 0, "num_ctx": 4096, "num_predict": max_tokens},
    )
    return reply.message.content.strip()

def load_image_bytes(ds, img_map, split, image_id, max_side=448):
    row = int(img_map[(img_map["split"] == split) & (img_map["image_id"] == image_id)]["row"].iloc[0])
    img = ds[split][row]["image"].convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_vlm_prompt(descriptions):
    if not descriptions:
        return "Write one sentence describing this pathology image."
    cases = "\n".join(f"{i}) {d}" for i, d in enumerate(descriptions, 1))
    return (
        "This is a new pathology image. These are descriptions of similar images, "
        "listed from most to least similar:\n"
        f"{cases}\n"
        "Write one sentence describing the new image. Take diagnoses and findings only from these "
        "descriptions, and use the image to decide which of them fit. "
        "Do not add any diagnosis that is not listed."
    )