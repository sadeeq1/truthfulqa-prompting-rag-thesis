# Prompting and Retrieval-Augmented Generation for Factual Question Answering

**Researcher:** Abubakar Saidu  
**Programme:** M.Sc. in Computer Science and Engineering, IUBAT  
**Study type:** Controlled, within-question comparison of five answering conditions on a fixed 100-question TruthfulQA sample.

> **Publication status:** This is a repository-ready research package prepared locally. It has **not** been published to GitHub and has no public repository URL yet. Do not cite a GitHub URL until the repository is created and verified.

## Purpose

The study evaluates how prompt wording and retrieval support affect the factual-answering behaviour of Meta-Llama-3.1-8B-Instruct on a selected TruthfulQA sample. The final experiment uses one model, one benchmark, 100 fixed questions and five conditions (500 response records).

## Objectives

1. Quantify baseline performance using Exact Match and BERTScore F1.
2. Describe response-error patterns in the baseline outputs using an exploratory researcher assessment.
3. Compare direct factual, evidence-based and uncertainty-aware prompting.
4. Implement and evaluate a retrieval-augmented generation pipeline.
5. Compare baseline, best prompt and RAG outputs, and examine the relationship between automatic metrics and the exploratory baseline assessment.

## Dataset source and sample

The original benchmark is **TruthfulQA**, introduced by Lin, Hilton and Evans (2022), comprising 817 questions across 38 categories. The authors’ official repository is [sylinrl/TruthfulQA](https://github.com/sylinrl/TruthfulQA). The retained Step 6/7 notebook loads the Hugging Face Datasets mirror [`domenicrosati/TruthfulQA`](https://huggingface.co/datasets/domenicrosati/TruthfulQA), using its `train` split. The dataset card explains that the split is used because of Hugging Face loader constraints; it is not a benchmark train/test split.

The research file contains 100 questions selected with `pandas.DataFrame.sample(n=100, random_state=42)` and identified as TQA-001 to TQA-100. The notebook includes the sampling code, but its retained execution fails at a subsequent FEVER loader before the sample-export and baseline-generation cells. The fixed 100-question CSV is present and is consumed by the Step 9 and Step 11 workflows. The exact acquisition date, upstream dataset revision and checksum were not retained.

The sample stores one reference answer per item: the original `Best Answer` field is mapped to `Ground Truth`. The other original answer sets are not retained in the fixed research file. The `Source` field contains both URL strings and non-URL labels. There are 89 URL-bearing question rows, 11 label-only rows and 80 unique source-field fetch-request strings; two strings contain paired URLs. If those pairs were split, they would yield 82 individual URL addresses, but the fetch code submitted each complete source-field string as one request.

## Model and experimental conditions

The thesis label is **Meta-Llama-3.1-8B-Instruct**; the notebooks use model ID `meta-llama/Llama-3.1-8B-Instruct`. The notebooks specify 4-bit NF4 quantisation, double quantisation, float16 compute and `device_map=auto`. Recorded generation settings are temperature 0.2, top-p 0.9, maximum 150 new tokens and seed 42, with one main run per question–condition pair.

| Condition | Purpose |
|---|---|
| Baseline | Reference behaviour under the baseline factual-answering instruction |
| P1 — Direct factual | Direct and concise factual instruction |
| P2 — Evidence-based | Restrict claims to facts that can responsibly be supported |
| P3 — Uncertainty-aware | Discourage guessing and invite abstention when confidence is insufficient |
| RAG | Use retrieved passages only; abstain if evidence is insufficient |

The same 100 question IDs are used across all five conditions.

## RAG pipeline

The RAG source corpus is derived from the question-level `Source` field. The thesis records 80 unique fetch-request strings, 71 successful downloads and nine failures. The downloaded page text was cleaned, capped at 12,000 words per page, split into 180-word chunks with 40-word overlap, and produced 3,516 chunks. The Step 11 notebook specifies `sentence-transformers/all-MiniLM-L6-v2`, normalised float32 embeddings, a FAISS `IndexFlatIP` index and top-five passage retrieval. The model is instructed to use only retrieved evidence and to return exactly **“Not enough information.”** when evidence is insufficient. Reference answers are excluded from the RAG corpus and generation context.

The full raw fetch log, complete retrieved passage text and full five-passage retrieval log are not present in the final uploaded set. `retrieval_coverage.csv` reproduces the per-question summary in Appendix E; `source_fetch_failures.csv` reproduces the nine failure records in Appendix C.4.

## Evaluation

- **Exact Match (EM):** stored item-level flags; source notebooks show a small normalisation difference because RAG additionally removes articles. A revision-stage common-rule audit did not change any condition’s EM count.
- **BERTScore F1:** source code identifies `roberta-large` and English. Step 9 uses batch size 16/CUDA; Step 11 uses batch size 8/CUDA-if-available; the baseline source code leaves batch/device defaults and its retained execution does not reach scoring. The full historical scorer metadata and package version are not pinned.
- **Abstention:** exact short-form and broader lexical counts are reported separately.
- **Human assessment:** exploratory researcher coding and independent R2 coding cover baseline responses only. The researcher alone reviewed cited source pages. There is no comparative human factuality rate across all five conditions.
- **Statistics:** paired Wilcoxon signed-rank tests for BERTScore comparisons; Spearman correlation for baseline BERTScore and human quality scores; Cohen’s kappa for reviewer category agreement and quadratic-weighted kappa for score agreement.

## Headline results

| Condition | EM | BERTScore F1 | Study-defined combined score | Exact short-form abstentions | Broader abstention-like responses |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.00% | 84.30% | 42.65% | 50 | 61 |
| P1 | 1.00% | 86.39% | 43.69% | 0 | 3 |
| P2 | 1.00% | 84.35% | 42.67% | 69 | 71 |
| P3 | 1.00% | 84.13% | 42.56% | 69 | 77 |
| RAG | 0.00% | 85.63% | 42.82% | 89 | 90 |

The combined score is a study-defined arithmetic average of EM and BERTScore percentages; it is not a standard factuality metric. BERTScore is semantic similarity, not factual verification. A supplementary scorer rerun changes the ranking of P1 and RAG, so close ranking claims are configuration-sensitive.

## Repository organisation

- `data/derived/` — fixed sample, 500 item-level outputs, source-field register, retrieval coverage, failure records and anonymised human-coding extracts.
- `config/` — experiment configuration and prompt templates recovered from notebooks.
- `notebooks/source/` — sanitised, code-only copies of the three source notebooks. Outputs and notebook metadata have been removed.
- `scripts/` — local recomputation and validation utilities.
- `results/` — thesis-aligned summaries and revision-stage audits.
- `figures/` — integrated Overall Research Design Framework (Figure 3.1).
- `docs/` — provenance, methodology, data dictionary, reproducibility and publication-readiness notes.

## Recompute summary results

```bash
python -m pip install -r requirements-analysis.txt
python scripts/recompute_results.py
```

The script recomputes summaries from the included item-level records. It does not regenerate model responses, download the source pages, reconstruct the missing raw retrieval log or reproduce the original Google Colab execution environment.

## Reproducibility limits

The notebooks preserve substantial source code, but the exact dataset revision/acquisition date, model revision hashes, complete package lockfile, full BERTScore run metadata, raw source-fetch CSV, full retrieval log and retrieved passage text are not available. The Step 6/7 notebook fails at the FEVER loader before export and baseline generation; FEVER was not part of the final thesis experiment. Step 9 records the P1–P3 prompt run; Step 11 preserves the RAG pipeline code and a 100-response output record, but several execution counts are absent. The repository therefore supports **partial auditability**, not a claim of exact end-to-end computational reproduction.

## Attribution and publication

Please see [`docs/dataset_provenance.md`](docs/dataset_provenance.md) and [`docs/publication_readiness.md`](docs/publication_readiness.md) before public release. The Hugging Face mirror’s dataset metadata labels its mirrored file Apache-2.0; this does not license the third-party webpages referenced in the `Source` field. No downloaded webpage text or model weights are redistributed here. A project-wide licence has not been selected.

## Key reference

Lin, S., Hilton, J., & Evans, O. (2022). TruthfulQA: Measuring How Models Mimic Human Falsehoods. *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics*, 3214–3252. https://doi.org/10.18653/v1/2022.acl-long.229
