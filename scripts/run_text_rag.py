import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag import build_prompt, generate, load_store, neighbours, random_neighbours

VARIANT = sys.argv[1] if len(sys.argv) > 1 else ""  
RUN = "text_only" + (f"_{VARIANT}" if VARIANT else "")
FIELDS = "tags" in VARIANT
LIST = "list" in VARIANT
TOKENS = 300 if LIST else 120
KEEP = {"random5", "k3", "k10"}  
OUT = ROOT / "data" / "outputs" / f"{RUN}_generations.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

store = load_store()
subset = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv")
done = set()
if OUT.exists():
    old = pd.read_csv(OUT)
    done = set(zip(old["image_id"], old["condition"]))

cache = {}  # identical prompts (the no-retrieval one) are generated only once
for n, (split, image_id, clean) in enumerate(zip(subset["split"], subset["image_id"], subset["clean"]), 1):
    conditions = [("none", []), ("random5", random_neighbours(store, 5, int(image_id[:8], 16), FIELDS))]
    conditions += [(f"k{k}", neighbours(store, split, image_id, k, FIELDS)) for k in (1, 3, 5, 10)]
    conditions = [c for c in conditions if not VARIANT or c[0] in KEEP]
    for name, descs in conditions:
        if (image_id, name) in done:
            continue
        prompt = build_prompt(descs, FIELDS, LIST)
        if prompt not in cache:
            cache[prompt] = generate(prompt, TOKENS)
        row = pd.DataFrame([{"split": split, "image_id": image_id, "clean": clean,
                             "condition": name, "prompt": prompt, "output": cache[prompt]}])
        row.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(n, "/", len(subset))