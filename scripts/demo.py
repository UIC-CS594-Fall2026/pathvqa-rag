import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from datasets import load_dataset
from PIL import Image

from src.rag import build_prompt, build_vlm_prompt, generate, load_image_bytes, load_store, neighbours

N = int(sys.argv[1]) if len(sys.argv) > 1 else 37  
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3   

store = load_store()
vecs, meta, train, index = store
pick = pd.read_csv(ROOT / "data" / "processed" / "test_subset.csv").iloc[N]
split, image_id = pick["split"], pick["image_id"]

# the image exactly as the VLM receives it (resized to 448 px)
img_map = pd.read_csv(ROOT / "data" / "processed" / "image_map.csv")
ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=str(ROOT / "data" / "raw"))
image = load_image_bytes(ds, img_map, split, image_id)
Image.open(io.BytesIO(image)).show()
print(f"test image {N} | clean (no text-identical train copy): {pick['clean']}")

# 1. retrieval: PLIP vector -> exact FAISS search over train images only
row = meta.index[(meta["split"] == split) & (meta["image_id"] == image_id)][0]
scores, _ = index.search(vecs[row:row + 1], K)
notes = neighbours(store, split, image_id, K, fields=True)
print(f"\n1. RETRIEVED: top {K} train images (similarity, note with labels and location)")
for s, n in zip(scores[0], notes):
    print(f"   {s:.3f}  {n}")

# 2. the three descriptions: image only, text-only with notes, VLM with notes
descs = {
    "VLM, image only": generate(build_vlm_prompt([]), image=image),
    "text-only + notes": generate(build_prompt(notes, fields=True)),
    "VLM + notes": generate(build_vlm_prompt(notes, fields=True), image=image),
}
print("\n2. DESCRIPTIONS")
for name, d in descs.items():
    print(f"   {name:<18}{d}")
print(f"   {'dataset text':<18}{meta.loc[row, 'description']}  (reference only, never shown to the model)")

# 3. the exam: the model sees one description and one held-out question, nothing else
questions = pd.read_csv(ROOT / "data" / "processed" / "question_set.csv")
print("\n3. EXAM (same answering prompt as the evaluation)")
for _, q in questions[questions["image_id"] == image_id].iterrows():
    hint = "Answer with only yes or no." if q["closed"] else "Answer in a few words."
    print(f"   Q: {q['question']}   real answer: {q['ans']}")
    for name, d in descs.items():
        prompt = (
            f"Description of a pathology image: {d}\n"
            f"Question: {q['question']}\n"
            f"Use only the description. If it does not say, give your best guess. {hint}"
        )
        print(f"      {name:<18}{generate(prompt, max_tokens=30)}")