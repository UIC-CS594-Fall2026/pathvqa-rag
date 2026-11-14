import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag import build_prompt, generate, load_store, neighbours

store = load_store()
true_text = store[1].set_index(["split", "image_id"])["description"]
subset = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv").head(3)

for split, image_id in zip(subset["split"], subset["image_id"]):
    descs = neighbours(store, split, image_id, 3)
    print("ACTUAL TEXT:", true_text[(split, image_id)])
    for d in descs:
        print("  neighbour:", d)
    print("MODEL OUTPUT:", generate(build_prompt(descs)), "\n")