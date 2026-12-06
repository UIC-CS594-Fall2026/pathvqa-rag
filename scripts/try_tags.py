import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag import build_prompt, generate, load_store, neighbours, random_neighbours

store = load_store()
subset = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv").head(3)
base = pd.read_csv(ROOT / "data" / "outputs" / "text_only_generations.csv")

for split, image_id in zip(subset["split"], subset["image_id"]):
    for name, descs in [("random5", random_neighbours(store, 5, int(image_id[:8], 16))),
                        ("k3", neighbours(store, split, image_id, 3))]:
        saved = base[(base["image_id"] == image_id) & (base["condition"] == name)].iloc[0]
        print(name, "prompt identical to baseline:", build_prompt(descs) == saved["prompt"])
    prompt = build_prompt(neighbours(store, split, image_id, 3, True), True)
    print(prompt)
    print("NEW     :", generate(prompt))
    print("BASELINE:", saved["output"], "\n")