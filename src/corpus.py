import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_qa():
    ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=str(RAW))
    img_map = pd.read_csv(PROCESSED / "image_map.csv")
    qa = pd.concat(
        [pd.DataFrame({"split": s, "question": ds[s]["question"], "answer": ds[s]["answer"]}) for s in ds],
        ignore_index=True,
    )
    assert (qa["split"].values == img_map["split"].values).all(), "row order differs from image_map.csv"
    qa["image_id"] = img_map["image_id"].values
    qa["ans"] = qa["answer"].str.strip().str.lower()
    qa["q_clean"] = qa["question"].str.lower().str.strip().str.rstrip("?")
    return qa


def label_kinds(qa):
    use = qa[qa["ans"] != "no"].copy()
    is_tag = use["q_clean"].str.contains(r"^is .+ present$|^what is present$", regex=True)
    is_where = use["q_clean"].str.startswith(("where is this", "where does this belong"))
    use["kind"] = "open"
    use.loc[use["ans"] == "yes", "kind"] = "statement"
    use.loc[is_tag | is_where, "kind"] = "label"
    return use


def to_statement(q):
    m = re.match(r"^does this image show (.+)$", q)
    if m:
        return "this image shows " + m.group(1)
    return re.sub(r"^(does|do|did|is|are|was|were|has|have) ", "", q)


def collapse(s):
    return re.sub(r"\b(\w+)( \1\b)+", r"\1", s)


def build_one(g):
    labels = g[g["kind"] == "label"]
    present = labels["q_clean"].str.extract(r"^is (.+) present$")[0].dropna().tolist()
    what = labels.loc[labels["q_clean"] == "what is present", "ans"].tolist()
    where = labels.loc[labels["q_clean"].str.startswith("where"), "ans"].tolist()

    stmts = [collapse(to_statement(q)) for q in g.loc[g["kind"] == "statement", "q_clean"]]
    had_statements = bool(stmts)
    o = g[(g["kind"] == "open") & ~g["q_clean"].str.startswith("how")]
    for q, a in zip(o["q_clean"], o["ans"]):
        if not had_statements or a not in ". ".join(stmts):
            stmts.append("this image shows " + a if q == "what does this image show" else q + "? " + a)

    tags = "; ".join(dict.fromkeys(present + what))
    location = "; ".join(dict.fromkeys(where))
    description = ". ".join(dict.fromkeys(stmts))

    from_tags = description == ""
    if from_tags:
        parts = []
        if tags:
            parts.append("this image shows " + tags.replace("; ", ", "))
        if location:
            parts.append("location: " + location.replace("; ", ", "))
        description = ". ".join(parts)

    return {"description": description, "tags": tags, "location": location, "from_tags": from_tags}


def build_corpus():
    use = label_kinds(load_qa())
    rows = []
    for (split, image_id), g in use.groupby(["split", "image_id"]):
        rows.append({"split": split, "image_id": image_id, **build_one(g)})
    return pd.DataFrame(rows)