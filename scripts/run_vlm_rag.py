import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from datasets import load_dataset

from src.rag import build_vlm_prompt, generate, load_image_bytes, load_store, neighbours, random_neighbours

VARIANT = sys.argv[1] if len(sys.argv) > 1 else ""
RUN = "vlm" + (f"_{VARIANT}" if VARIANT else "")
FIELDS = "tags" in VARIANT
LIST = "list" in VARIANT
TOKENS = 300 if LIST else 120
KEEP = {"random5", "k3", "k10"}
OUT = ROOT / "data" / "outputs" / f"{RUN}_generations.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

store = load_store()
subset = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv")
img_map = pd.read_csv(ROOT / "data" / "processed" / "image_map.csv")
ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=str(ROOT / "data" / "raw"))

done = set()
if OUT.exists():
    old = pd.read_csv(OUT)
    done = set(zip(old["image_id"], old["condition"]))

for n, (split, image_id, clean) in enumerate(zip(subset["split"], subset["image_id"], subset["clean"]), 1):
    conditions = [("none", []), ("random5", random_neighbours(store, 5, int(image_id[:8], 16), FIELDS))]
    conditions += [(f"k{k}", neighbours(store, split, image_id, k, FIELDS)) for k in (1, 3, 5, 10)]
    conditions = [c for c in conditions if not VARIANT or c[0] in KEEP]
    todo = [(name, descs) for name, descs in conditions if (image_id, name) not in done]
    if not todo:
        continue
    image = load_image_bytes(ds, img_map, split, image_id)
    for name, descs in todo:
        prompt = build_vlm_prompt(descs, FIELDS, LIST)
        row = pd.DataFrame([{"split": split, "image_id": image_id, "clean": clean, "condition": name,
                             "prompt": prompt, "output": generate(prompt, TOKENS, image=image)}])
        row.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(n, "/", len(subset))