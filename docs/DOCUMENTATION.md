# A VectorDB + RAG Recommendation for Pathology

CS 594: Vector Databases, Fall 2026, University of Illinois Chicago.
Retrieval-augmented descriptions of pathology images, using PathVQA, PLIP, FAISS, Chroma and a local LLM.

## 1. Team

| Member | Contribution |
|---|---|
| Piyush Sonawane | The whole project: dataset audit, description corpus, embeddings, FAISS and Chroma indexes, retrieval evaluation, text-only and VLM generation, question-based evaluation, follow-up experiments, documentation |

## 2. Project description

Pathology images in PathVQA come with questions and answers but no captions. The question this project asks: if a new image has no text, can we describe it using the text of similar images that already have some?

The system embeds a new image with PLIP, finds the most similar training images in a vector index, and gives their text notes to a local model that writes a description. I compare two versions of the generator:

- **Text-only LLM:** sees only the retrieved notes.
- **VLM:** the same model checkpoint, but it also sees the new image.

I judge a description by whether a model can answer held-out PathVQA questions about the image from that description alone. This is a research prototype. It is not a diagnosis tool, and nobody with pathology training reviewed any output.

## 3. Datasets and functionalities

### Dataset

`flaviagiammarino/path-vqa` from Hugging Face, loaded with `datasets`.

| Split | Rows | Unique images |
|---|---|---|
| train | 19,654 | 2,599 |
| validation | 6,259 | 832 |
| test | 6,719 | 858 |

Each row is one question and answer for an image, so several rows belong to the same image.

### Assumptions

- **Images, not rows.** Rows are grouped into images by an MD5 hash of the RGB pixels and the image size (`data/processed/image_map.csv`).
- **Descriptions come from the dataset's own text.** There are no captions, so each image's description is built from its "yes" questions ("does this image show X" becomes "this image shows X"), plus open question-and-answer fragments when an image has no statement. Every "no" question is dropped, because it is a "yes" question with its subject swapped for a phrase from another caption and says nothing true about the image.
- **Labels are kept apart.** Organ and diagnosis labels go to a `tags` field and location answers to `location`, not into the description.
- **Images with only labels** get a description built from `tags` and `location`, flagged `from_tags`. Nine images with no usable text are left out.
- **Corpus:** 4,280 images (train 2,592, validation 831, test 857). Only the 2,592 train images go into the vector index.
- **Test set:** 150 random test images (seed 0), chosen because every image needs several slow local generations. 562 questions (up to 2 yes/no and 2 open per image).
- **Clean subset:** 98 of the 150 images have no train image with an identical description. PathVQA splits by image, but the same figure can appear more than once, so near-copies exist across splits. The clean subset is the headline result.

### Functionalities

- Embed images with PLIP and search a train-only index for the nearest images.
- Generate a description from the neighbours' notes, text-only or with the image.
- Run the question-based evaluation and score yes/no accuracy and open-answer word overlap.
- Compare any two runs with a paired bootstrap.
- Prompt variants: organ labels and location added to each note, or a list of findings instead of one sentence.

## 4. System architecture

```
          build time                                run time (per test image)

 PathVQA rows                              new test image
     |                                          |
 group by image, build descriptions         PLIP embedding (512-d)
     |                                          |
 corpus.csv (description, tags, location)   FAISS flat index (train only) --> k nearest train images
     |                                          |
 PLIP embeddings of train images            their descriptions (+ tags, location)
     |                                          |
 FAISS index + Chroma collection            prompt --> qwen3-vl:4b-instruct (Ollama)
                                                |       text-only: notes only
                                                |       VLM: notes + the image
                                           generated description
                                                |
                          held-out question + description --> same model answers
                                                |
                                  score: yes/no accuracy, open F1 and recall
```

**Embedding.** PLIP (`vinid/plip`, a CLIP ViT-B/32 trained on pathology) turns every image into a 512-number vector, L2-normalized so inner product equals cosine. Embedding runs once as its own step, before any LLM, so the two never compete for GPU memory.

**Vector storage and retrieval.** FAISS holds the 2,592 train vectors. All experiments use the exact flat index; HNSW and IVF were built only for the speed comparison. A Chroma collection (`pathvqa_train`) stores the same vectors with each description and its metadata, and supports metadata filters.

**RAG.** The retrieved descriptions, ordered from most to least similar, go into a prompt. The model writes one sentence (or a list, in the list variant) using only findings in those notes. Conditions per image: `none` (no retrieval), `random5` (5 random train notes, a length-matched control), `k1`, `k3`, `k5`, `k10` (nearest neighbours), and `oracle` (the test image's own description, an upper bound used only for the text-only baseline).

**Evaluation.** A second call gives the model one description and one question. Only that one question is ever in the prompt, never the image's other questions, because 88% of open answers appear word for word inside another question about the same image.

## 5. Implementation details

| Part | Tool | Why |
|---|---|---|
| Image embeddings | PLIP (`vinid/plip`) through `transformers` and `torch` | Trained on pathology images. CLIP (`openai/clip-vit-base-patch32`) was compared |
| Exact search | FAISS `IndexFlatIP` | 2,592 vectors, so exact search is fast and gives the ground truth |
| Approximate search | FAISS HNSW (M=16) and IVF (nlist=50) | For the speed and recall comparison |
| Vector store with metadata | Chroma | Keeps descriptions and `tags`, `location`, `from_tags` next to the vectors |
| Generator and answerer | `qwen3-vl:4b-instruct` served by Ollama | Fits a 4 GB GPU. Vision-capable, so one checkpoint serves both systems |
| Relevance for retrieval scoring | scikit-learn TF-IDF | Defines "similar description" when scoring retrieval |
| Data handling | `datasets`, pandas, numpy, Pillow | |

Design decisions:

- **One checkpoint for both systems.** The only difference between the text-only and VLM runs is the image.
- **Settings:** temperature 0, context 4096, output cap 120 tokens (300 for list runs). The query image is resized to at most 448 pixels on the long side.
- **Search over train only**, so a test image can never retrieve itself or another test image.
- **Frozen prompts.** Prompts were tuned on the first three test images, then frozen. Those three images are inside the 150.
- **Retrieval scoring has two definitions of relevant.** A: the query and neighbour share one of 12 body-system labels. B: TF-IDF similarity of the descriptions (gain 1 at 0.3, gain 2 at 0.5; thresholds set by reading example pairs).
- **Typicality score** (mean similarity to the 5 nearest train images) flags images that look unusual to PLIP, such as X-rays and composites.

## 6. Installation and execution

### Requirements

Python 3.9.7 on Windows 11. I ran everything on a laptop with 16 GB RAM and a GTX 1650 (4 GB). Main versions: torch 2.6.0+cu118, transformers 4.57.6, faiss-cpu 1.13.0, chromadb 1.5.9, Ollama 0.40.15.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Ollama

Install Ollama, pull the model, and keep the server running while you generate or answer. If your models are not in the default folder, set `OLLAMA_MODELS` and start the server by hand, because the tray app ignored the variable for me:

```powershell
$env:OLLAMA_MODELS = "E:\ollama\models"
ollama serve
```

In a second terminal:

```powershell
ollama pull qwen3-vl:4b-instruct
```

Run time on my laptop: about 90 seconds per image for the text-only run (all six conditions) and 30 to 50 seconds per image for the VLM run. If a run stalls, press Ctrl+C, restart `ollama serve` and rerun the same command. The runs resume.

### Build the data, embeddings and indexes

The dataset is downloaded into `data/raw/` on first use.

```powershell
jupyter notebook notebooks\01_explore.ipynb     # dataset audit, writes data\processed\image_map.csv
python scripts\build_corpus.py                  # writes data\processed\corpus.csv
python scripts\embed_images.py                  # PLIP embeddings (CLIP with arguments)
python scripts\build_chroma.py                  # Chroma collection in indexes\chroma
```

The notebooks `02_indexes`, `03_outliers` and `04_retrieval_eval` build the FAISS indexes, the typicality scores and the retrieval tables.

### Test set and questions

```powershell
python scripts\pick_test_set.py
python scripts\build_question_set.py
```

### Generate, answer and score

Baseline runs (six conditions):

```powershell
python scripts\run_text_rag.py
python scripts\run_vlm_rag.py
python scripts\check_generations.py text_only vlm
python scripts\run_answers.py text_only
python scripts\run_answers.py vlm
python scripts\score_answers.py text_only
python scripts\score_answers.py vlm
```

Prompt variants take a name (`tags` for labels and location, `tags_list` for labels plus the list output) and run only `random5`, `k3` and `k10`. Output files get the variant name, for example `text_only_tags_list_generations.csv`:

```powershell
python scripts\run_text_rag.py tags
python scripts\check_generations.py text_only_tags
python scripts\run_answers.py text_only_tags
python scripts\score_answers.py text_only_tags
```

### Compare runs

```powershell
python scripts\bootstrap_answers.py
python scripts\compare_runs.py
python scripts\headline_tests.py
python scripts\compare_variants.py text_only text_only_tags
python scripts\compare_variants.py text_only_tags vlm_tags
python scripts\yesno_vs_always_yes.py text_only_tags vlm_tags
```

Outputs go to `data/outputs/` (ignored by git). The result files are copied to `results/` and committed.

## 7. Evaluation

### Setup

- 150 test images (98 clean), 562 questions: 281 yes/no and 281 open; 240 are label-type (organ or location) and 322 finding-type.
- **Yes/no:** accuracy. Always answering "yes" scores 0.541 on all images and 0.560 on clean images, so that is the bar to beat.
- **Open:** word-overlap F1 and recall against the real answer, after lowercasing and removing punctuation and "a/an/the".
- **Statistics:** paired bootstrap over images (2,000 resamples), 95% interval on the difference. "Clear" means the interval excludes 0. Comparisons were not corrected for multiple testing.
- All numbers below are clean images, as yes/no accuracy / open F1. The full tables, with all images and with label-type and finding-type splits, are in `docs/audit_notes.md`.

### Retrieval (PLIP vs CLIP vs random, clean queries)

| Metric | PLIP | CLIP | random |
|---|---|---|---|
| Same body system at rank 1 (A hit@1) | 0.521 | 0.501 | 0.059 |
| Related description in top 10 (B hit@10) | 0.327 | 0.304 | 0.031 |
| B nDCG@10 | 0.128 | 0.109 | 0.004 |

For speed, at 2,592 vectors every index answers in under 0.4 ms. HNSW (efSearch 32) keeps 0.998 recall against exact search at 0.054 ms, against 0.371 ms for the flat index.

### Generation

Text-only:

| Setup | Baseline | With labels | With labels and list |
|---|---|---|---|
| none | 0.451 / 0.012 | | |
| random5 | 0.445 / 0.016 | 0.445 / 0.021 | 0.495 / 0.011 |
| k3 | 0.555 / 0.042 | 0.588 / 0.088 | 0.599 / 0.059 |
| k10 | 0.566 / 0.054 | 0.604 / 0.083 | 0.626 / 0.044 |

VLM:

| Setup | Baseline | With labels | With labels and list |
|---|---|---|---|
| none (image only) | 0.527 / 0.045 | | |
| random5 | 0.505 / 0.030 | 0.495 / 0.035 | 0.467 / 0.024 |
| k3 | 0.571 / 0.055 | 0.593 / 0.089 | 0.593 / 0.117 |
| k10 | 0.588 / 0.041 | 0.615 / 0.088 | 0.632 / 0.112 |

The oracle (the image's own description, text-only) reaches 0.813 / 0.430.

### What worked

- **Retrieval beats no retrieval and random retrieval.** Open F1 on all images is about 0.08 with the nearest neighbours against 0.01 with none or random. About half of that comes from near-copies. On clean images it is 0.04 to 0.05.
- **Organ-level retrieval works.** Among clean queries that have a body-system label, the nearest neighbour shares it 52% of the time, against 6% for random.
- **Adding labels and location to each note** clearly helped label-type open questions. Open F1 went from 0.064 to 0.207 at k3 for text-only and from 0.082 to 0.188 for the VLM (all images, intervals far from 0). Open F1 on clean images also rose at k3 in both runs.
- **On all images**, yes/no accuracy with labels at k3 and k10 is clearly above always-yes (about +0.11 in both systems).

### What did not work

- **Finding-level retrieval is weak.** On clean queries only 33% have a related neighbour anywhere in the top 10. Unusual images (X-rays, composites) retrieve badly.
- **Yes/no on clean images is not shown to beat always-yes** in any run. Every interval includes 0.
- **The image adds little once neighbours are present.** The VLM clearly beats text-only with no retrieval (open F1 +0.057 on all images), but with real neighbours no k3 or k10 difference is clear.
- **More neighbours did not help consistently.** In the baseline, k10 is not distinguishable from k1.
- **The list output did not beat the one-sentence prompt.** For text-only, open F1 dropped clearly at k3 and k10 (about -0.05 on all images). Its yes/no gain also appears on `random5`, so it looks like a change in how the model answers, not better use of the notes. For the VLM nothing at k3 or k10 was clear. The VLM looks better than text-only in list format only because the text-only list does worse than its own labels run.
- The one-sentence prompt with labels and location is the best setup found.

### Limitations

- **Small sample.** 150 test images (98 clean) and 562 questions. A difference under about 3 points of open F1 or 10 points of yes/no accuracy cannot be resolved. "Not shown" does not mean "shown to be absent".
- **Word-overlap scoring** penalizes paraphrases ("x-ray" against "radiographic"), and many questions are auto-generated from captions and garbled. It may understate the VLM. A meaning-based judge, ROUGE and BERTScore were not run.
- **Clean removes only text-identical copies.** Near-copies with different wording remain.
- **Prompts were tuned on three test images** that are inside the 150. The labels note was revised once on the same three.
- **Corpus roughness.** 52 descriptions contain a raw "where does this part belong to?" question and answer, because the location rule missed that phrasing. Grammar is not repaired.
- **List runs are capped at 300 tokens.** About 31 of 150 `k10` lists in each run are over 150 words, and some are cut off. One text-only `k3` output is a repeated fragment list with a made-up tag.
- **One 4B model on a laptop,** one run at temperature 0, one general embedding model compared with PLIP. BiomedCLIP and CONCH were not tested.
- **No expert review.** The share of non-histology images (about 1 in 7 in a 12-image sample) is a rough guess.
- One image shared by train and validation was meant to be excluded from validation scoring. I have not confirmed that it was.

## 8. AI usage disclosure

See AI_USAGE.md
