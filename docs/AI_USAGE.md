# AI Usage Disclosure

CS 594: Vector Databases, Fall 2026
Author: Piyush Sonawane (pathology RAG project)

**Tool used:** Claude Sonnet 5.5


## 1. Understanding and guidance

- Explaining PathVQA, PLIP and the retrieval steps: what the search step builds, what organ-level and finding-level retrieval mean, and why the evaluation uses 150 test images.
- Explaining how to read paired bootstrap intervals, the always-yes baseline and "clear" results.
- Help with Ollama on Windows (models folder, starting the server by hand, recovering a stalled run) and with grouping changes into git commits.

## 2. Code

- **Prompt variants:** for the labels and list experiments, the AI proposed the code changes. They touch `src/rag.py`, `run_text_rag.py` and `run_vlm_rag.py`.
- **Diagnostic commands:** short Python and PowerShell one-liners for counting rows, checking output lengths and finding made-up text.

## 3. Experiment design and analysis

- Helped design the evaluation: the held-out question exam, the clean subset, the always-yes baseline and the paired bootstrap over images.
- Helped interpret results and flagged caveats, for example that the list prompt's yes/no gain also appears on random cases, so it is probably not better retrieval.

## 4. Prompts

- Drafted the wording of the generation prompts, the note about labels and location, and the list task for the text-only and VLM runs.

## 5. Documentation

- `DOCUMENTATION.md`: drafted docs and the repo layout, then edited by me.
- `README.md`: drafted readme