# Clinical Prescription Information Extraction & Entity-Guided Summarization

**Research/Information-Organization Tool** — Not a diagnostic or prescribing system. Always confirm prescription details with a doctor or pharmacist.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Setup & Installation](#-setup--installation)
- [Running the Application](#-running-the-application)
- [Model Evaluation Results](#-model-evaluation-results)
- [Project Status](#-project-status)
- [Folder Structure](#-folder-structure)
- [Contributing](#-contributing)
- [License](#-license)
- [Citation](#-citation)

---

## 📖 Overview

Clinical prescriptions contain critical information such as medication names, dosage, frequency, treatment duration, and symptoms. However, this information is often stored as unstructured text or images, making it difficult for software systems to process automatically.

This project presents a **complete prescription information extraction framework** that connects:

- **OCR** (Optical Character Recognition) for prescription images
- **Multiple NER approaches** (Rule-Based, CRF, Random Forest, BioBERT)
- **Prescription completeness analysis**
- **Entity-guided summarization**

The system accepts either clinical text or a prescription image and outputs structured clinical information with an automatically selected NER model.

---

## 🚀 Features

### Core Capabilities

- **🔍 Text & Image Input** — Process clinical text or prescription images (OCR automatically applied)
- **🤖 Automatic Model Selection** — Evaluates multiple NER models and selects the best performer
- **📊 Entity Extraction** — Identifies: MEDICATION, DOSAGE, FREQUENCY, DURATION, SYMPTOM
- **✅ Completeness Analysis** — Checks for missing clinical fields
- **📝 Entity-Guided Summarization** — Generates grounded summaries (no hallucinations)
- **📷 OCR Pipeline** — Tesseract-based OCR with image preprocessing

### NER Models Evaluated

| Model | Type | Status |
|-------|------|--------|
| **Rule-Based** | Lexicon + Regex | ✅ Done |
| **CRF** | Sequence Labeling | ✅ Done |
| **Random Forest** | Token Classification | ✅ Done |
| **BioBERT** | Biomedical Transformer | ✅ Done |

---

## 📊 Model Evaluation Results

### Overall Performance

![Micro-F1 Comparison](images/micro-f1-comp-allmodels.png)

*Figure 1: Micro-F1 comparison across all evaluated models.*

| Model | Precision | Recall | Micro-F1 | Macro-F1 | Latency (s) |
|-------|-----------|--------|----------|----------|-------------|
| Rule-Based | 0.917 | 0.786 | 0.846 | 0.721 | 0.0021 |
| **CRF** | **1.000** | **0.929** | **0.963** | **0.800** | 0.0774 |
| Random Forest | 0.706 | 0.857 | 0.774 | 0.611 | 0.0367 |
| BioBERT | 0.923 | 0.857 | 0.889 | 0.750 | 0.2771 |

### Per-Entity Performance

![Per-Entity F1 Comparison](images/per-entity-comp.png)

*Figure 2: Per-entity F1 scores across all evaluated models.*

| Model | Medication | Dosage | Frequency | Duration | Symptom |
|-------|------------|--------|-----------|----------|---------|
| Rule-Based | 0.857 | 1.000 | 0.750 | 1.000 | 0.000 |
| **CRF** | **1.000** | **1.000** | **1.000** | **1.000** | 0.000 |
| Random Forest | 0.889 | 1.000 | 0.667 | 0.500 | 0.000 |
| BioBERT | 1.000 | 1.000 | 0.750 | 1.000 | 0.000 |

### Dataset Statistics

![Clinical Note Length Distribution](images/clinical_note_length.png)

*Figure 3: Distribution of clinical note lengths in the dataset.*

![Entity Distribution](images/entity_distribution.png)

*Figure 4: Distribution of entity types in the annotated dataset.*

---

## 📁 Project Structure

clinical_ner_project/
├── app/
│ └── streamlit_app.py # Streamlit web interface
├── data/
│ ├── mtsamples.csv # Raw dataset (4,999 records)
│ ├── candidate_records.csv # 1,515 medication-relevant records
│ ├── drug_dictionary.txt # 5,920-entry drug name dictionary
│ ├── crf_training_data.json # CRF training data
│ └── annotated/ # Corrected Label Studio exports
├── scripts/
│ ├── 01_filter_medication_records.py
│ ├── 02_build_drug_dictionary.py
│ ├── 03_bootstrap_tagger.py
│ ├── 09_prepare_crf_data.py
│ ├── 10_train_crf_model.py
│ ├── 11_crf_with_features.py
│ ├── 14_biobert_inference.py
│ ├── 15_train_random_forest.py
│ └── 16_compare_baselines.py
├── src/
│ ├── ocr.py # Image → Text conversion
│ ├── ner_rule_based.py # Rule-Based NER
│ ├── crf_ner.py # CRF NER implementation
│ ├── completeness.py # Prescription completeness checker
│ ├── summarizer.py # Entity-guided summarization
│ ├── pipeline.py # End-to-end pipeline orchestration
│ ├── model_selector.py # Automatic model selection
│ └── prescription_post_processor.py # Table format parsing
├── models/
│ ├── best_model.json # Automatically selected model
│ ├── crf_model.pkl # Trained CRF model
│ └── evaluation_results.json # Model evaluation metrics
├── images/ # README images
│ ├── clinical_note_length.png
│ ├── entity_distribution.png
│ ├── micro-f1-comp-allmodels.png
│ └── per-entity-comp.png
├── paper/ # LaTeX source for research paper
├── requirements.txt
└── README.md

text

---

## 📊 Dataset

### Source
The project uses clinical text derived from the **MTSamples** clinical transcription dataset, which contains approximately 5,000 clinical notes covering various medical contexts.

### Data Preparation
1. **Filtering**: 1,515 medication-relevant records identified
2. **Drug Dictionary**: 5,920 drug name entries compiled
3. **Annotation**: 150 records pre-annotated for five entity categories:
   - MEDICATION
   - DOSAGE
   - FREQUENCY
   - DURATION
   - SYMPTOM

### Download Instructions

```bash
# Clone the repository
git clone https://github.com/yourusername/clinical_ner_project.git
cd clinical_ner_project

# Download MTSamples dataset (requires registration)
# Option 1: Direct download from MTSamples website
# https://www.mtsamples.com/site/pages/download.php

# Option 2: Use the provided script
python scripts/download_mtsamples.py

# Place the downloaded file in data/mtsamples.csv
⚙️ Setup & Installation
Prerequisites
Python 3.10+

Tesseract OCR engine

Git

Step 1: Clone the Repository
bash
git clone https://github.com/yourusername/clinical_ner_project.git
cd clinical_ner_project
Step 2: Install Tesseract OCR
Linux (Ubuntu/Debian)
bash
sudo apt-get update
sudo apt-get install tesseract-ocr tesseract-ocr-eng
macOS
bash
brew install tesseract
Windows
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

Step 3: Create and Activate Virtual Environment
bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/macOS)
source venv/bin/activate
Step 4: Install Python Dependencies
bash
pip install --upgrade pip
pip install -r requirements.txt
Step 5: Download NLTK Data
bash
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"
Step 6: Verify Installation
bash
python -c "import pytesseract; import streamlit; import sklearn; print('✅ All dependencies installed successfully!')"
🏃 Running the Application
Start the Streamlit Web Interface
bash
streamlit run app/streamlit_app.py
The application will open in your browser at http://localhost:8501

Usage Examples
Input Type 1: Text Prescription
text
Patient: John Smith
Prescription: Metformin 500 mg - Take twice daily with meals - 30 days
Input Type 2: Prescription Image
Upload an image of a printed prescription (PNG, JPG, JPEG)

Testing with Sample Data
bash
# Test the pipeline with sample text
python -c "from src.pipeline import run_pipeline; result = run_pipeline(text='Metformin 500 mg - Take twice daily - 30 days'); print('\n'.join([f'{e.label}: {e.text}' for e in result.entities]))"

# Test with a printed prescription image
python -c "from src.pipeline import run_pipeline; from PIL import Image; result = run_pipeline(image=Image.open('data/test_prescription.png')); print('\n'.join([f'{e.label}: {e.text}' for e in result.entities]))"
📈 Model Training
Train CRF Model
bash
python scripts/10_train_crf_model.py
Train Random Forest Model
bash
python scripts/15_train_random_forest.py
Evaluate All Models
bash
python scripts/16_compare_baselines.py
Run Automatic Model Selection
bash
python -m src.model_selector
📊 Project Status
Component	Status
Data Acquisition (MTSamples)	✅ Done
Medication-Relevance Filtering	✅ Done (1,515 candidates)
Drug Dictionary	✅ Done (5,920 entries)
Bootstrap Tagger / Pre-annotation	✅ Done (150 records)
Manual Annotation Correction	✅ Done
Rule-Based NER (Baseline 1)	✅ Done
CRF (Baseline 2)	✅ Done
Random Forest (Baseline 3)	✅ Done
BioBERT (Baseline 4)	✅ Done
Completeness Checker	✅ Done
Entity-Guided Summarizer	✅ Done
OCR Pipeline	✅ Done
Streamlit App	✅ Done
Model Training Scripts	✅ Done
Evaluation Metrics & Comparison	✅ Done
Research Paper (LaTeX)	✅ Done
Automatic Model Selection	✅ Done
Prescription Post-Processor	✅ Done
📝 Citation
If you use this work in your research, please cite:

bibtex
@article{fayyaz2026prescription,
  title={From Prescription Images to Structured Clinical Information: An OCR, NER, and Entity-Guided Summarization Framework},
  author={Fayyaz, Kashaf},
  journal={COMSATS University Islamabad},
  year={2026}
}
👥 Contributing
Contributions are welcome! Please follow these steps:

Fork the repository

Create a feature branch (git checkout -b feature/amazing-feature)

Commit your changes (git commit -m 'Add some amazing feature')

Push to the branch (git push origin feature/amazing-feature)

Open a Pull Request

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.