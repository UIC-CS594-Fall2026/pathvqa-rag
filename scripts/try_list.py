import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag import build_prompt, generate, load_store, neighbours

store = load_store()
subset = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv")
saved = pd.read_csv(ROOT / "data" / "outputs" / "text_only_tags_generations.csv")

longest = max(len(build_prompt(neighbours(store, s, i, 10, True), True, True))
              for s, i in zip(subset["split"], subset["image_id"]))
print("longest k10 prompt:", longest, "characters, about", longest // 3, "tokens (limit 4096, 200 kept for the answer)\n")

for split, image_id in zip(subset["split"].head(3), subset["image_id"].head(3)):
    old = saved[(saved["image_id"] == image_id) & (saved["condition"] == "k3")].iloc[0]
    descs = neighbours(store, split, image_id, 3, True)
    print("labels prompt identical to saved:", build_prompt(descs, True) == old["prompt"])
    prompt = build_prompt(descs, True, True)
    out = generate(prompt, 200)
    print(prompt)
    print("LIST  :", out, f"({len(out.split())} words)")
    print("LABELS:", old["output"], "\n")