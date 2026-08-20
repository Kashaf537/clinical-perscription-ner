# Clinical Prescription Information Extraction & Entity-Guided Summarization

**Research / Information-Organization Tool** — Not a diagnostic or prescribing system. Always verify prescription information with a qualified doctor or pharmacist.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Approach](#-approach)
- [Key Features](#-key-features)
- [NER Models](#-ner-models)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Setup and Installation](#-setup-and-installation)
- [Running the Application](#-running-the-application)
- [Model Training and Evaluation](#-model-training-and-evaluation)
- [Evaluation Results](#-evaluation-results)
- [Project Status](#-project-status)
- [Safety and Limitations](#-safety-and-limitations)
- [Citation](#-citation)
- [Contributing](#-contributing)
- [License](#-license)

---

## 📖 Overview

Clinical prescriptions contain important information such as **medication names, dosage, frequency, treatment duration, and symptoms**. This information is frequently stored as unstructured clinical text or prescription images, making it difficult to process automatically.

This project develops an end-to-end **clinical prescription information extraction framework** that converts unstructured prescription information into structured clinical entities.

The system combines:

- 📷 **OCR** for converting prescription images into text
- 🧠 **Named Entity Recognition (NER)** for clinical information extraction
- 📊 **Multiple NER approaches** for comparative evaluation
- ✅ **Prescription completeness analysis**
- 📝 **Entity-guided summarization**
- 🎯 **Automatic model selection**
- 🖥️ **Streamlit interface** for interactive use

The system focuses on five clinical entity types:

| Entity | Description |
|---|---|
| `MEDICATION` | Medication or drug names |
| `DOSAGE` | Medication dosage or strength |
| `FREQUENCY` | How often a medication should be taken |
| `DURATION` | Treatment duration |
| `SYMPTOM` | Symptoms or clinical complaints |

---

# 🔬 Approach

The project follows a modular pipeline that progressively converts raw prescription information into structured clinical information.

```text
                  ┌─────────────────────┐
                  │   Prescription      │
                  │   Text / Image      │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │     OCR Pipeline    │
                  │  Image → Clinical   │
                  │       Text          │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │   Clinical NER      │
                  │                     │
                  │ Rule-Based          │
                  │ CRF                 │
                  │ Random Forest       │
                  │ BioBERT             │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Model Evaluation &  │
                  │ Model Selection     │
                  └──────────┬──────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │ Structured Clinical Entities │
              │                              │
              │ MEDICATION                   │
              │ DOSAGE                       │
              │ FREQUENCY                    │
              │ DURATION                     │
              │ SYMPTOM                      │
              └──────────────┬───────────────┘
                             │
                  ┌──────────┴──────────┐
                  ▼                     ▼
       ┌──────────────────┐   ┌────────────────────┐
       │ Completeness     │   │ Entity-Guided      │
       │ Analysis         │   │ Summarization      │
       └──────────────────┘   └────────────────────┘


🚀 Key Features
🔍 Text and Image Input

Process either:

Clinical prescription text
Prescription images
📷 OCR Pipeline

Uses Tesseract-based OCR and image preprocessing to convert prescription images into text.

🤖 Multiple NER Approaches

Four approaches are implemented and evaluated:

Rule-Based NER
CRF
Random Forest
BioBERT
🎯 Automatic Model Selection

The system compares model performance and identifies the strongest model according to the evaluation results.

📊 Clinical Entity Extraction

Extracts:

MEDICATION
DOSAGE
FREQUENCY
DURATION
SYMPTOM
✅ Completeness Analysis

Checks whether expected clinical information has been identified.

📝 Entity-Guided Summarization

Creates structured, concise summaries based on extracted entities.

🖥️ Streamlit Application

Provides an interactive interface for processing clinical text and prescription images.

🧠 NER Models
Model	Approach	Description	Status
Rule-Based NER	Lexicon + Regex	Uses clinical patterns and drug dictionaries	✅ Complete
CRF	Sequence Labeling	Uses contextual token-level features	✅ Complete
Random Forest	Token Classification	Uses engineered lexical, contextual and clinical features	✅ Complete
BioBERT	Transformer	Biomedical language representation model	✅ Complete

The project therefore provides a comparison between:

Rules
  ↓
Classical Statistical ML
  ↓
Feature-Based ML
  ↓
Biomedical Transformer
📁 Project Structure
clinical_ner_project/
│
├── app/
│   └── streamlit_app.py
│       # Streamlit web interface
│
├── data/
│   ├── mtsamples.csv
│   │   # MTSamples clinical dataset
│   │
│   ├── candidate_records.csv
│   │   # Medication-relevant records
│   │
│   ├── drug_dictionary.txt
│   │   # Drug name dictionary
│   │
│   ├── crf_training_data.json
│   │   # Prepared training data
│   │
│   └── annotated/
│       # Corrected Label Studio annotations
│
├── scripts/
│   ├── 01_filter_medication_records.py
│   ├── 02_build_drug_dictionary.py
│   ├── 03_bootstrap_tagger.py
│   ├── 09_prepare_crf_data.py
│   ├── 10_train_crf_model.py
│   ├── 11_crf_with_features.py
│   ├── 14_biobert_inference.py
│   ├── 15_train_random_forest.py
│   └── 16_compare_baselines.py
│
├── src/
│   ├── ocr.py
│   │   # Prescription image → text
│   │
│   ├── ner_rule_based.py
│   │   # Rule-Based NER
│   │
│   ├── crf_ner.py
│   │   # CRF NER implementation
│   │
│   ├── completeness.py
│   │   # Prescription completeness analysis
│   │
│   ├── summarizer.py
│   │   # Entity-guided summarization
│   │
│   ├── pipeline.py
│   │   # End-to-end pipeline orchestration
│   │
│   ├── model_selector.py
│   │   # Automatic model selection
│   │
│   └── prescription_post_processor.py
│       # Prescription table-format processing
│
├── models/
│   ├── best_model.json
│   │   # Selected model configuration
│   │
│   ├── crf_model.pkl
│   │   # Trained CRF model
│   │
│   └── evaluation_results.json
│       # Model evaluation results
│
├── images/
│   ├── clinical_note_length.png
│   ├── entity_distribution.png
│   ├── micro-f1-comp-allmodels.png
│   └── per-entity-comp.png
│       # README evaluation figures
│
├── notebooks/
│   # Experiments, training and analysis
│
├── paper/
│   # LaTeX research paper
│
├── requirements.txt
├── README.md
└── .gitignore
📊 Dataset
MTSamples

The project uses clinical text derived from the MTSamples clinical transcription dataset, containing approximately 5,000 clinical notes across different medical contexts.
⚙️ Setup and Installation
Prerequisites

Make sure the following are installed:

Python 3.10+
Git
Tesseract OCR
pip
Virtual environment support
1. Clone the Repository
git clone https://github.com/Kashaf537/prescription-ai-pipeline.git
cd prescription-ai-pipeline
2. Create a Virtual Environment
Windows
python -m venv venv
venv\Scripts\activate
Linux / macOS
python3 -m venv venv
source venv/bin/activate
3. Install Python Dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
4. Install Tesseract OCR
Windows

Install Tesseract from:

https://github.com/UB-Mannheim/tesseract/wiki

After installation, make sure the Tesseract executable is available to the project.

If required, configure the executable path in the OCR module.

Ubuntu / Debian
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng
macOS
brew install tesseract
5. Download NLTK Resources

The project uses NLTK tokenization and POS-tagging components.

Run:

python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

If your installed NLTK version requests additional resources, download the resources indicated by the error message.

6. Verify Installation

Run:

python -c "import pytesseract; import streamlit; import sklearn; print('All dependencies installed successfully!')"
🏃 Running the Application

Start the Streamlit application:

streamlit run app/streamlit_app.py

The application will normally be available at:

http://localhost:8501
🧪 Example Usage
Text Input

Example:

Patient: John Smith


Prescription:
Metformin 500 mg - Take twice daily with meals - 30 days

The system can identify information such as:

MEDICATION : Metformin
DOSAGE     : 500 mg
FREQUENCY  : twice daily
DURATION   : 30 days
Image Input

Upload a prescription image in:

PNG
JPG
JPEG

The pipeline performs:

Image
  ↓
OCR
  ↓
Clinical Text
  ↓
NER
  ↓
Structured Entities
  ↓
Completeness / Summary
📈 Model Training and Evaluation
Train CRF
python scripts/10_train_crf_model.py
Train Random Forest
python scripts/15_train_random_forest.py
Compare Models
python scripts/16_compare_baselines.py
Run Model Selection
python -m src.model_selector
📊 Evaluation Results
Overall Performance

Micro-F1 comparison across all evaluated NER models.

Model	Precision	Recall	Micro-F1	Macro-F1	Latency (s)
Rule-Based	0.917	0.786	0.846	0.721	0.0021
CRF	1.000	0.929	0.963	0.800	0.0774
Random Forest	0.706	0.857	0.774	0.611	0.0367
BioBERT	0.923	0.857	0.889	0.750	0.2771

Based on the reported evaluation, CRF achieved the strongest overall Micro-F1 score, while the rule-based approach provided the lowest latency.

## 📊 Model Evaluation Results

### Overall Performance

![Micro-F1 Comparison](./images/micro-f1-comp-allmodels.png)

*Micro-F1 comparison across all evaluated NER models.*

---

### Per-Entity Performance

![Per-Entity F1 Comparison](./images/per-entity-comp.png)

*Per-entity F1 comparison across the evaluated models.*

---

### Dataset Statistics

#### Clinical Note Length Distribution

![Clinical Note Length Distribution](./images/clinical_note_length.png)

*Distribution of clinical note lengths in the dataset.*

#### Entity Distribution

![Entity Distribution](./images/entity_distribution.png)

*Distribution of annotated clinical entity types.*
