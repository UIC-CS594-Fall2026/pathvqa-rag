import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag import generate

RUN = sys.argv[1] if len(sys.argv) > 1 else "text_only"
OUT = ROOT / "data" / "outputs" / f"{RUN}_answers.csv"
questions = pd.read_csv(ROOT / "data" / "processed" / "question_set.csv")
gens = pd.read_csv(ROOT / "data" / "outputs" / f"{RUN}_generations.csv")
CONDITIONS = [c for c in ["none", "random5", "k1", "k3", "k5", "k10"] if c in set(gens["condition"])] + (["oracle"] if RUN == "text_only" else [])
corpus = pd.read_csv(ROOT / "data" / "processed" / "corpus.csv").fillna("")

# the description each version provides: the generated text, or the image's own text for the oracle
desc = {(r.image_id, r.condition): r.output for r in gens.itertuples()}
desc.update({(r.image_id, "oracle"): r.description for r in corpus[corpus["split"] == "test"].itertuples()})

done = set()
if OUT.exists():
    old = pd.read_csv(OUT)
    done = set(zip(old["qid"], old["condition"]))

cache = {}  # identical prompts are answered only once
for qid, q in questions.iterrows():
    for cond in CONDITIONS:
        if (qid, cond) in done:
            continue
        hint = "Answer with only yes or no." if q["closed"] else "Answer in a few words."
        prompt = (
            f"Description of a pathology image: {desc[(q['image_id'], cond)]}\n"
            f"Question: {q['question']}\n"
            f"Use only the description. If it does not say, give your best guess. {hint}"
        )
        if prompt not in cache:
            cache[prompt] = generate(prompt, max_tokens=30)
        row = pd.DataFrame([{"qid": qid, "image_id": q["image_id"], "condition": cond, "pred": cache[prompt]}])
        row.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    if qid % 20 == 0:
        print(qid, "/", len(questions))