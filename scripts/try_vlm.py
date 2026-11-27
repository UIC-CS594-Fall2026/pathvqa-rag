import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from datasets import load_dataset

from src.rag import generate, load_store, neighbours

store = load_store()
pick = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv").iloc[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
img_map = pd.read_csv(ROOT / "data" / "processed" / "image_map.csv")
row = int(img_map[(img_map["split"] == pick["split"]) & (img_map["image_id"] == pick["image_id"])]["row"].iloc[0])
ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=str(ROOT / "data" / "raw"))
img = ds[pick["split"]][row]["image"].convert("RGB")
img.thumbnail((448, 448))
buf = io.BytesIO()
img.save(buf, format="PNG")
image = buf.getvalue()

cases = "\n".join(f"{i}) {d}" for i, d in enumerate(neighbours(store, pick["split"], pick["image_id"], 3), 1))
prompts = {
    "image only": "Write one sentence describing this pathology image.",
    "image + k3": (
        "This is a new pathology image. These are descriptions of similar images, "
        "listed from most to least similar:\n"
        f"{cases}\n"
        "Write one sentence describing the new image. Take diagnoses and findings only from these "
        "descriptions, and use the image to decide which of them fit. "
        "Do not add any diagnosis that is not listed."
    ),
}
print("ACTUAL TEXT:", store[1].set_index(["split", "image_id"])["description"][(pick["split"], pick["image_id"])])
print("image size sent:", img.size)
for name, p in prompts.items():
    t = time.time()
    out = generate(p, image=image)
    print(f"{name} ({time.time() - t:.0f}s):", out)