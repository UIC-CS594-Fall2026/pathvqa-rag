# Retrieval-Augmented Descriptions for Pathology Images

CS 594: Vector Databases - Programming Project

University of Illinois Chicago | Fall 2026  

Instructor: A. Asudeh  

Course website: https://asudeh.github.io/teaching/archive/cs594fall26

Author: Piyush Sonawane

Demo video: [Watch the video here](https://drive.google.com/file/d/1LVu95v6_01CXAgcWd8NfgBZ2Hy8Lj1oQ/view?usp=sharing)

## Overview

PathVQA has pathology images with questions and answers but no captions. This project asks whether a new image can be described using the text of similar images that already have some.

The pipeline:

1. Embed the new image with PLIP.
2. Find its nearest images in a FAISS index built from the training images only.
3. Give those images' text notes to a local model (`qwen3-vl:4b-instruct` through Ollama), which writes a description.

I compare two generators that use the same model checkpoint. The **text-only** version sees only the retrieved notes. The **VLM** version also sees the new image.

A description is judged by whether the model can answer held-out PathVQA questions about the image from that description alone. This is a research prototype and not a diagnosis tool.

## What I compared

| Setup | Meaning |
|---|---|
| `none` | no retrieval |
| `random5` | 5 random training notes (length-matched control) |
| `k1`, `k3`, `k5`, `k10` | the k nearest training images |
| `oracle` | the image's own description (upper bound, text-only only) |

Prompt variants, run on `random5`, `k3` and `k10`: organ labels and location added to each note, and a list of findings instead of one sentence.

**Data:** 4,280 images (2,592 train in the index, 150 random test images for evaluation, 98 of them "clean" with no text-identical train copy). 562 held-out questions. Details are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Repository layout

```
notebooks/        dataset audit, indexes, typicality scores, retrieval evaluation
scripts/          corpus, embeddings, test set, generation, answering, scoring, comparisons
src/              corpus building (corpus.py) and prompts and retrieval (rag.py)
results/          generations, answers and scored files from the runs
docs/             DOCUMENTATION.md, AI_USAGE.md, audit_notes.md
requirements.txt  Python packages
```

`data/` and `indexes/` are created when you run the scripts. Raw data, processed data, embeddings and indexes are git-ignored. The result files from my runs are in `results/`.

## Setup

Python 3.9.7 on Windows 11. I ran everything on a laptop with 16 GB RAM and a GTX 1650 (4 GB).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com), start the server, and pull the model:

```powershell
ollama serve
ollama pull qwen3-vl:4b-instruct
```

If your models are not in the default folder, set `OLLAMA_MODELS` before `ollama serve`.

## Running

The full steps, with every variant and comparison, are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md). In short:

```powershell
python scripts\build_corpus.py          # description corpus from PathVQA
python scripts\embed_images.py          # PLIP embeddings
python scripts\build_chroma.py          # Chroma collection
python scripts\pick_test_set.py         # 150 test images
python scripts\build_question_set.py    # 562 held-out questions

python scripts\run_text_rag.py          # text-only generations
python scripts\run_vlm_rag.py           # VLM generations
python scripts\run_answers.py text_only
python scripts\score_answers.py text_only
```

Add a variant name to the generation script (`tags`, `tags_list`) to run a prompt variant. Run times on my laptop: about 90 seconds per image for the text-only run and 30 to 50 seconds per image for the VLM run.

## Results

Clean images, yes/no accuracy / open-question F1. Always answering "yes" scores 0.560 on yes/no.

| Setup | Text-only | VLM |
|---|---|---|
| none | 0.451 / 0.012 | 0.527 / 0.045 |
| random5 | 0.445 / 0.016 | 0.505 / 0.030 |
| k3 | 0.555 / 0.042 | 0.571 / 0.055 |
| k10 | 0.566 / 0.054 | 0.588 / 0.041 |
| k3 with labels | 0.588 / 0.088 | 0.593 / 0.089 |
| k10 with labels | 0.604 / 0.083 | 0.615 / 0.088 |

- Retrieval clearly beats no retrieval and random retrieval on open questions, but about half of that gain comes from near-copies of the test image in the training set.
- Adding organ labels and location to each note clearly helped label-type questions (open F1 from 0.064 to 0.207 at k3 for text-only on all images).
- The VLM helps when there is no retrieval, but adds nothing detectable once neighbours are in the prompt.
- The list-style output did not beat the one-sentence prompt.
- On clean images, yes/no accuracy is not shown to beat always answering "yes".

## Conclusion

PLIP retrieval gives real help over no retrieval, mostly at organ level and for near-copies. The one-sentence prompt with organ labels and location is the best setup I found. Finding-level retrieval is weak, and with 98 clean images, small differences cannot be resolved.

## Limitations

- 150 test images and 562 questions, one 4B model on a laptop, and uncorrected multiple comparisons.
- Word-overlap scoring penalizes paraphrases. No meaning-based judge was run.
- Prompts were tuned on three test images that are inside the 150.
- Descriptions are built from PathVQA's own question-and-answer text, and nobody with pathology training reviewed any output.

The full list is in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Documentation

- [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md): architecture, implementation, execution and evaluation
- [docs/AI_USAGE.md](docs/AI_USAGE.md): AI usage disclosure

## Acknowledgments

This work was done for CS 594: Vector Databases, taught by Prof. A. Asudeh at UIC. It builds on PathVQA, PLIP, FAISS, Chroma, Ollama and Qwen3-VL.