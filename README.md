# Clinical Prescription Information Extraction & Entity-Guided Summarization

A pipeline for extracting structured prescription information — medications, dosages, frequencies, durations, and symptoms — from clinical text and photographed prescriptions, flagging missing fields, and generating summaries grounded only in verified extracted entities.

> **Scope note:** This is a research / information-organization tool. It is **not** a diagnostic or prescribing system. Always confirm prescription details with a doctor or pharmacist.

---

## Overview

Clinical prescriptions and notes routinely contain unstructured information critical to patient safety. This project builds an end-to-end system that:

- Accepts either typed clinical text or an uploaded prescription **image** (via OCR)
- Extracts five entity types: `MEDICATION`, `DOSAGE`, `FREQUENCY`, `DURATION`, `SYMPTOM`
- Flags **missing** required fields instead of guessing at them
- Produces an **entity-guided summary** — built only from sentences that already contain verified entities, so it cannot state a fact absent from the source document
- Compares five extraction approaches: rule-based, CRF, an enhanced CRF, Random Forest, and a Transformer (BERT / BioBERT), plus an ensemble

The labeled training data was built without any pre-existing annotations, using a weak-supervision pipeline (Med7 + negspaCy) after manual annotation proved too error-prone to scale.

---

## Project Structure

```
.
├── data/
│   ├── annotated/
│   │   ├── auto_labeled_silver.json            # weak-supervision output (raw)
│   │   └── auto_labeled_silver_resolved.json    # after overlap resolution — USE THIS ONE
│   ├── candidate_records.csv                    # 726 unique, medication-relevant records
│   ├── crf_training_data.json                   # converted (token, POS, label) format for CRF/RF
│   ├── drug_dictionary.txt                       # ~5,900-entry medication name dictionary
│   └── mtsamples.csv                             # raw source corpus (4,999 records) — see Dataset section to download
├── images/                                       # charts used in this README (see Results)
├── models/                                       # saved trained model artifacts (.pkl)
├── notebooks/
│   └── 01_eda_preprocessing.ipynb                # EDA + justified preprocessing decisions
├── paper/                                        # IEEE-format LaTeX research paper
├── scripts/                                      # data pipeline & training scripts (see below)
├── src/
│   ├── completeness.py                           # flags missing required fields
│   ├── crf_ner.py                                # shared CRF base class
│   ├── medication_validator.py                   # validates OCR-extracted medications against RxNorm
│   ├── model_selector.py                         # automatically evaluates and selects the best NER model
│   ├── ner_highlighter.py                         # grounded entity validation + highlighting
│   ├── ner_rule_based.py                          # Baseline 1: dictionary + regex NER
│   ├── ocr.py                                     # OCR (Tesseract) + dosage-error correction
│   ├── pipeline.py                                # orchestrates OCR → NER → completeness → summary
│   ├── prescription_post_processor.py             # structured extraction for table-formatted printed prescriptions
│   └── summarizer.py                              # entity-guided extractive summarization
├── debug_crf.py                                   # CRF debugging utility
├── requirements.txt
└── streamlit_app.py                               # deployed web application
```

---

## Dataset

| | |
|---|---|
| Name | [MTSamples — Medical Transcriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) |
| Raw size | 4,999 records, ~40 medical specialties |
| After deduplication + relevance filtering | **726 unique, medication-relevant records** |
| Labeling method | Weak supervision — Med7 (MIMIC-III pretrained) + negspaCy (negation detection) + custom regex (SYMPTOM) |
| License | Public, no access restrictions (unlike n2c2/MIMIC-III, which require a Data Use Agreement) |

### Downloading the dataset

1. Create a free [Kaggle](https://www.kaggle.com) account if you don't have one.
2. Download the dataset from **[kaggle.com/datasets/tboyle10/medicaltranscriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)** (or use the Kaggle CLI: `kaggle datasets download -d tboyle10/medicaltranscriptions`).
3. Unzip and place the CSV at:
   ```
   data/mtsamples.csv
   ```
4. Run the filtering script to regenerate the working subset (or use the pre-built `data/candidate_records.csv` already included):
   ```bash
   python scripts/01_filter_medication_records.py
   ```

### Entity distribution

![Entity distribution across the 726-record corpus](images/entity_distribution.png)

`DURATION` scarcity is a genuine property of the source data — only ~4% of unique MTSamples records mention a duration at all — not an extraction failure. See the `Known Limitations` section.

### Clinical note length

![Clinical note length distribution](images/clinical_note_length.png)

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install Tesseract OCR (separate from the pip package)
#    Windows: https://github.com/UB-Mannheim/tesseract/wiki
#    macOS:   brew install tesseract
#    Linux:   sudo apt-get install tesseract-ocr

# 4. Install Med7 + negspaCy (needed for the weak-supervision labeling step)
pip install spacy negspacy
pip install https://huggingface.co/kormilitzin/en_core_med7_lg/resolve/main/en_core_med7_lg-any-py3-none-any.whl

# 5. NLTK resources (needed for CRF/Random Forest tokenization + POS tagging)
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"
```

**Always run scripts from the project root** — all paths (`data/...`, `models/...`) are relative to it.

---

## Running the Project

### A. Just run the app (fastest path — works immediately, no training needed)

```bash
streamlit run streamlit_app.py
```

Supports both pasted text and prescription image upload. Automatically uses whichever model `src/model_selector.py` has selected as best (see below).

### B. Rebuild the dataset from scratch

```bash
python scripts/01_filter_medication_records.py     # mtsamples.csv → candidate_records.csv (726 unique records)
python scripts/02_build_drug_dictionary.py          # rebuilds data/drug_dictionary.txt (optional — already built)
```

### C. Generate labeled training data (weak supervision)

```bash
python scripts/09_auto_label_pipeline.py            # Med7 + negspaCy + regex → auto_labeled_silver.json
python scripts/12_resolve_overlaps.py                # fixes overlapping spans → auto_labeled_silver_resolved.json
python scripts/10_summarize_silver_dataset.py        # sanity-check: entity counts, coverage, overlap check
```

> Use `auto_labeled_silver_resolved.json` for everything downstream — not the unresolved file.

### D. Train the baseline models

```bash
python scripts/09_prepare_crf_data.py                # converts silver data → data/crf_training_data.json
python scripts/10_train_crf_model.py                 # Baseline 2: CRF
python scripts/11_crf_with_features.py                # Baseline 2b: CRF + drug-dictionary/dosage features
python scripts/train_random_forest.py                 # Baseline 4: Random Forest
python scripts/train_biobert.py                        # Baseline 3 / Proposed Improvement: BERT / BioBERT
```

`train_biobert.py` trains either the general-domain or biomedical model depending on `model_name` — see the `main()` call at the bottom of the file.

### E. Compare all models and auto-select the best

```bash
python scripts/16_compare_baselines.py
python -m src.model_selector
```

`model_selector.py` evaluates every trained model and saves the winner to `models/best_model.json`, which the app reads automatically.

---

## Results

Full evaluation across all five models on the complete 726-record corpus:

![Micro-F1 comparison across all models](images/micro-f1-comp-allmodels.png)

![Per-entity F1 comparison](images/per-entity-comp.png)

---

## Known Limitations

- Training data is **silver-standard** (machine-labeled via Med7 + negspaCy), not human-verified — no formal inter-annotator agreement statistic exists
- `DURATION` coverage (18% of records) reflects genuine sparsity in the source corpus, and is expected to limit any model's ability to learn this category as reliably as the other four
- General-purpose OCR (Tesseract) performs poorly on handwritten prescriptions; works well on printed ones — see `src/ocr.py` for the dosage-digit correction applied
- Regional prescription formatting (e.g., non-U.S. dosing notation such as "1 Morning, 1 Night") required manual pattern additions and may not generalize to all formats without further extension

---

## Requirements

See `requirements.txt`. Core dependencies: `pandas`, `scikit-learn`, `sklearn-crfsuite`, `spacy`, `negspacy`, `pytesseract`, `streamlit`, `transformers`, `torch`, `nltk`.

---

## License

Add your license here.