# Step 12 Notes: Hand Review of 12 Training Images

Date: 2026-11-01
Phase: 1 (Understand the dataset), checklist step 12

## How this review was done

- 12 train images were reviewed: 6 from the generic-template group and 6 from the sentence-style group (the two groups from step 9, using seed 1).
- Image type labels were assigned by eye, without pathology expertise: G = gross specimen, M = microscope slide, O = other (X-ray, drawing, multi-panel composite).
- Draft descriptions were written only from the dataset's own question-answer text. No outside medical knowledge was added, and "no" answers were skipped.
- Expert review of the content is not available. This is a limitation to state in the final report.

## Image labels

| Image ID | Style group | Label | Note |
| --- | --- | --- | --- |
| be28af | generic-template | G | |
| 2590cb | generic-template | G | |
| 6cb391 | generic-template | G | |
| cf2d5d | generic-template | O | Text mentions x-ray and angiogram; corrected from M |
| 151b42 | generic-template | M | |
| 4c9a33 | generic-template | G | |
| ece232 | sentence-style | M | |
| e5cafb | sentence-style | O | Two-panel composite: a drawing of heart valves and a gross heart specimen |
| ca845a | sentence-style | M | |
| 892c21 | sentence-style | M | |
| cba6cb | sentence-style | M | |
| e8a29e | sentence-style | M | |

Totals: G = 4, M = 6, O = 2.

## Draft descriptions (built from dataset text only)

| Image ID | Draft description |
| --- | --- |
| be28af | This image shows lung, squamous cell carcinoma. Organ system: respiratory. Location: lung. |
| 2590cb | This image shows gastric ulcer. Organ system: gastrointestinal. |
| 6cb391 | Photo of face and neck with multiple nodular lesions consisting of neoplastic plasma cells, IgA type, 73yo man. Present: multiple myeloma. Location: skin. |
| cf2d5d | X-ray horizontal sections of ventricle showing penetrating artery distribution quite good. Angiogram. Organ system: cardiovascular. Location: heart. |
| 151b42 | This image shows pancreas, microthrombi, thrombotic thrombocytopenic purpura. Organ system: endocrine. |
| 4c9a33 | This image shows neural tube defect. |
| ece232 | The neoplastic promyelocytes have abnormally coarse and numerous azurophilic granules. Other characteristic findings include a cell in the center of the field with multiple needlelike Auer rods. |
| e5cafb | Vegetations are on the valves of the left heart, shown on the mitral valve as seen from the left ventricle. |
| ca845a | The interstitium contains several epithelioid cell granulomas with central areas of caseation necrosis. These granulomas are surrounded by Langhans' giant cells and a mantle of lymphocytes. |
| 892c21 | The intervening parenchyma consists of primitive connective tissue and cartilage. There are cysts lined by flattened epithelium. |
| cba6cb | Gouty tophus, showing central aggregates of urate crystals, is surrounded by inflammatory cells, fibroblasts and occasional giant cells. |
| e8a29e | This is a silver stain preparation of brain tissue from a patient with Lyme disease meningoencephalitis. |

## Rules for Phase 2 (description corpus)

1. **Drop all "no" pairs.** They are fake twins of "yes" questions with a swapped phrase (step 7). Even when a "no" question reads like a true sentence (cba6cb), the open pairs for that image carry the same facts, so nothing is lost.
2. **Keep one copy of each fact.** Sentence-style images repeat each fact 3-4 times (open fragments plus the "yes" question). Use the "yes" question as the sentence; if no "yes" question exists, join the open question and answer.
3. **For generic images, prefer the "does this image show X?" question** over the answer to "what does this image show?" when it is longer (be28af: "lung" vs. "lung, squamous cell carcinoma"; 151b42: "pancreas" vs. "pancreas, microthrombi, thrombotic thrombocytopenic purpura").
4. **Collapse repeats**, such as the same "what is present?" answer appearing twice.
5. **Store organ-system labels and location separately** (for example "respiratory", "lung"), not inside the description. They are needed in Phase 4 to define relevant neighbors.
6. **Light cleanup only.** Un-invert "does the X contain..." into a statement and collapse repeated words in garbled questions. Do not rewrite grammar further.

## Findings from the review

- Pair counts overstate content: be28af has 5 usable pairs but only 3 distinct facts, and 4c9a33 has 2 pairs but one fact. The step 10 thin-image counts are probably too low, so Phase 2 should also count distinct facts per image.
- In this sample, 4 of 6 generic-template images are gross (G) and 5 of 6 sentence-style images are microscopic (M). Treat this as a tendency in a small sample, not a rule.
- Non-histology images (O) are common: 2 of these 12, plus the skull X-ray and the two-panel composite seen in step 9. PLIP was trained mainly on microscopy, so these will likely retrieve worse. Plan: flag them in Phase 3 (images far from all others in PLIP space) and report Phase 6 results with and without them.
- Generic-template images have short facts plus organ labels; sentence-style images have full-sentence facts. The corpus rules must work for both.

## Open items

- Confirm the six rules by building descriptions for all train images and comparing against the 12 drafts above (first step of Phase 2).
- Decide how to count distinct facts per image.