import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.corpus import build_corpus

corpus = build_corpus()
corpus.to_csv(ROOT / "data" / "processed" / "corpus.csv", index=False)

print(corpus.groupby("split").size())
print(corpus.groupby("split")["from_tags"].sum())
print("empty descriptions:", int((corpus["description"] == "").sum()))