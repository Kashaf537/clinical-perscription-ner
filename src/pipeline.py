"""
Clinical Prescription Intelligence Pipeline
============================================

Pipeline:

    Text / Image
        ↓
    OCR (image only)
        ↓
    Automatic NER Model Selection
        ↓
    Selected NER Model
        ↓
    Entity Normalization
        ↓
    Clean CRF Entities
        ↓
    Post-Processing
        ↓
    Extract Frequencies & Durations
        ↓
    Clean Extracted Entities
        ↓
    Completeness Analysis
        ↓
    Entity-Guided Summarization

Supported NER models:

    - RuleBasedNER
    - ClinicalCRFNER
    - RandomForestNER
    - BioBERTNER

IMPORTANT:
BioBERT is loaded directly from Hugging Face:

    Kashaf23/clinical-prescription-biobert

The rest of the application remains model-independent.
All models expose:

    extract_entities(text) -> List[Entity]
"""

# =====================================================================
# IMPORTS
# =====================================================================

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any

import importlib
import json
import sys
import os
import re

import torch
from PIL import Image

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
)

# src/pipeline.py - At the top after imports

# ============================================================
# FIX: CORRECT PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

print("=" * 70)
print("🔍 PIPELINE PATH DEBUG")
print("=" * 70)
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"models dir: {PROJECT_ROOT / 'models'}")
print(f"CRF model exists: {(PROJECT_ROOT / 'models' / 'crf_model.pkl').exists()}")
print("=" * 70)

# Fix: Use correct model paths
MODELS_DIR = PROJECT_ROOT / "models"
CRF_MODEL_PATH = MODELS_DIR / "crf_model.pkl"
CRF_ADVANCED_PATH = MODELS_DIR / "crf_advanced.pkl"

print(f"Using CRF_MODEL_PATH: {CRF_MODEL_PATH}")


# =====================================================================
# FIX: CORRECT PROJECT ROOT FOR DEPLOYMENT
# =====================================================================

# Get the correct project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add to path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Debug: Print paths
print("=" * 70)
print("🔍 PIPELINE PATH DEBUG")
print("=" * 70)
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"__file__: {__file__}")

# =====================================================================
# PROJECT IMPORTS
# =====================================================================

from src.ner_rule_based import Entity

from src.completeness import (
    check_completeness,
    CompletenessReport,
)

from src.summarizer import summarize

from src import ocr as ocr_module


# =====================================================================
# OPTIONAL CRF IMPORT
# =====================================================================

try:
    from src.crf_ner import ClinicalCRFNER
except ImportError:
    ClinicalCRFNER = None
    print("⚠️ ClinicalCRFNER not available")


# =====================================================================
# IMPORT POST-PROCESSOR
# =====================================================================

POST_PROCESSOR_AVAILABLE = False

post_process_printed_prescription = None
merge_entities = None
is_printed_prescription = None
clean_post_processor_entities = None
extract_frequencies_from_text = None
extract_durations_from_text = None


try:

    from src.prescription_post_processor import (
        post_process_printed_prescription as _post_process,
        merge_entities as _merge,
        is_printed_prescription as _is_printed,
        clean_entities as _clean_entities,
        extract_frequencies_from_text as _extract_freq,
        extract_durations_from_text as _extract_dur,
    )

    post_process_printed_prescription = _post_process
    merge_entities = _merge
    is_printed_prescription = _is_printed
    clean_post_processor_entities = _clean_entities
    extract_frequencies_from_text = _extract_freq
    extract_durations_from_text = _extract_dur

    POST_PROCESSOR_AVAILABLE = True

    print("✅ Prescription post-processor loaded successfully")


except ImportError:

    try:

        from prescription_post_processor import (
            post_process_printed_prescription as _post_process,
            merge_entities as _merge,
            is_printed_prescription as _is_printed,
            clean_entities as _clean_entities,
            extract_frequencies_from_text as _extract_freq,
            extract_durations_from_text as _extract_dur,
        )

        post_process_printed_prescription = _post_process
        merge_entities = _merge
        is_printed_prescription = _is_printed
        clean_post_processor_entities = _clean_entities
        extract_frequencies_from_text = _extract_freq
        extract_durations_from_text = _extract_dur

        POST_PROCESSOR_AVAILABLE = True

        print(
            "✅ Prescription post-processor loaded successfully "
            "(relative)"
        )

    except ImportError as error:

        print(
            f"⚠️ Prescription post-processor not available: {error}"
        )

        print(
            "   Expected file: "
            "src/prescription_post_processor.py"
        )


# =====================================================================
# FIX: CORRECT PATHS FOR DEPLOYMENT
# =====================================================================

MODELS_DIR = PROJECT_ROOT / "models"
print(f"MODELS_DIR: {MODELS_DIR}")
print(f"MODELS_DIR exists: {MODELS_DIR.exists()}")

EVALUATION_RESULTS_PATH = (
    MODELS_DIR / "evaluation_results.json"
)

BEST_MODEL_PATH = (
    MODELS_DIR / "best_model.json"
)


# =====================================================================
# CRF MODEL PATH - FIXED
# =====================================================================

CRF_MODEL_PATHS = [
    MODELS_DIR / "crf_model.pkl",
    MODELS_DIR / "crf_advanced.pkl",
]

print("\n🔍 Checking CRF model paths:")
for path in CRF_MODEL_PATHS:
    print(f"   {path} -> exists: {path.exists()}")

CRF_MODEL_PATH = None

for path in CRF_MODEL_PATHS:
    if path.exists():
        CRF_MODEL_PATH = path
        print(f"✅ Found CRF model at: {CRF_MODEL_PATH}")
        break

if CRF_MODEL_PATH is None:
    print("⚠️ CRF model not found! Using default path.")
    CRF_MODEL_PATH = MODELS_DIR / "crf_model.pkl"

print(f"✅ Using CRF_MODEL_PATH: {CRF_MODEL_PATH}")


# =====================================================================
# HUGGING FACE BIOBERT MODEL
# =====================================================================

BIOBERT_MODEL_NAME = (
    "Kashaf23/clinical-prescription-biobert"
)


# =====================================================================
# DEVICE
# =====================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"🧠 NER device: {DEVICE}"
)


# =====================================================================
# OCR CONFIGURATION
# =====================================================================

OCR_CONFIDENCE_WARNING_THRESHOLD = 55.0


# =====================================================================
# PIPELINE RESULT
# =====================================================================

@dataclass
class PipelineResult:

    source_text: str

    used_ocr: bool

    ocr_confidence: Optional[float]

    ocr_low_confidence_warning: bool

    entities: List[Entity]

    completeness: CompletenessReport

    summary: str

    model_used: str

    model_metrics: Dict[str, Any]


# =====================================================================
# TEXT PREPROCESSING - FIX FOR DIFFERENT INPUT FORMATS (NO REGEX ERRORS)
# =====================================================================

def preprocess_prescription_text(text: str) -> str:
    """
    Preprocess prescription text to improve entity extraction.
    Handles different text formats and adds structure.
    NO REGEX LOOK-BEHIND ERRORS - uses simple string operations.
    """
    if not text:
        return text
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Check if text already has Rx or structured format
    has_rx = re.search(r'Rx|Prescription|orders', text, re.IGNORECASE)
    has_medication = re.search(r'\b(?:mg|mcg|ml|g|iu|tablet|capsule|take|daily)\b', text, re.IGNORECASE)
    
    # If no Rx prefix but has medication patterns, add structure
    if not has_rx and has_medication:
        # Try to identify medication lines
        lines = text.split('. ')
        if len(lines) > 1:
            # Look for lines that contain medication patterns
            med_lines = []
            for line in lines:
                if re.search(r'\b(?:mg|mcg|ml|take|daily|tablet|capsule|prescribed)\b', line, re.IGNORECASE):
                    med_lines.append(line)
            
            if med_lines:
                # Create structured format
                structured = "Rx:\n"
                for i, line in enumerate(med_lines, 1):
                    structured += f"{i}) {line}\n"
                text = structured
    
    # FIXED: Use simple string replacement without variable-width look-behind
    # Replace patterns like "500 mg -" with "500 mg\n- "
    # First, handle patterns with a space after the unit
    text = re.sub(r'(mg|mcg|ml|g|iu|tablet|capsule)\s+[-–]\s+', r'\1\n- ', text, flags=re.IGNORECASE)
    
    # Also handle patterns without a space after the unit (e.g., "500mg -")
    text = re.sub(r'(mg|mcg|ml|g|iu|tablet|capsule)[-–]\s+', r'\1\n- ', text, flags=re.IGNORECASE)
    
    # Add "Take" prefix if missing for frequency patterns
    text = re.sub(r'(\d+\s*mg)\s+(once|twice|three)\s+daily', r'\1 - Take \2 daily', text, flags=re.IGNORECASE)
    
    return text


# =====================================================================
# SAFE JSON LOADER
# =====================================================================

def load_json_file(path: Path) -> Any:

    """
    Safely load a JSON file.
    """

    if not path.exists():

        raise FileNotFoundError(
            f"Required JSON file was not found: {path}"
        )

    try:

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON file: {path}"
        ) from error


# =====================================================================
# MODEL SELECTION
# =====================================================================

def get_selected_model_information() -> Dict[str, Any]:

    """
    Load automatically selected NER model.
    """

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # Create best_model.json if missing
    # ---------------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        try:

            from src.model_selector import (
                AutomaticModelSelector
            )

            selector = AutomaticModelSelector(
                selection_path=str(
                    BEST_MODEL_PATH
                )
            )

            selector.run()

        except Exception as error:

            print(
                f"⚠️ Automatic model selection failed: {error}"
            )

            print(
                "Falling back to Rule-Based NER"
            )

            default_data = {

                "selected_model": "Rule-Based",

                "selection_reason":
                    "Fallback due to selection failure",

                "metrics": {

                    "model": "Rule-Based",

                    "precision": 0.0,

                    "recall": 0.0,

                    "micro_f1": 0.0,

                    "macro_f1": 0.0,

                    "latency": 0.0,

                }

            }

            with open(
                BEST_MODEL_PATH,
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    default_data,
                    file,
                    indent=4,
                )

    # ---------------------------------------------------------------
    # Verify file
    # ---------------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            "models/best_model.json was not created."
        )

    # ---------------------------------------------------------------
    # Load
    # ---------------------------------------------------------------

    data = load_json_file(
        BEST_MODEL_PATH
    )

    if not isinstance(data, dict):

        raise ValueError(
            "best_model.json must contain a JSON object."
        )

    return data


# =====================================================================
# MODEL NAME EXTRACTION
# =====================================================================

def extract_model_name(
    model_information: Dict[str, Any]
) -> str:

    """
    Extract selected model name.
    """

    candidates = [

        model_information.get(
            "selected_model"
        ),

        model_information.get(
            "best_model"
        ),

        model_information.get(
            "model"
        ),

        model_information.get(
            "name"
        ),

    ]

    for candidate in candidates:

        if candidate is not None:

            candidate_string = str(
                candidate
            ).strip()

            if candidate_string:

                return candidate_string

    print(
        "⚠️ Could not extract model name."
    )

    print(
        "Using Rule-Based NER."
    )

    return "Rule-Based"


# =====================================================================
# MODEL NAME NORMALIZATION
# =====================================================================

def normalize_model_name(
    model_name: str
) -> str:

    normalized = (

        str(model_name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")

    )

    while "__" in normalized:

        normalized = normalized.replace(
            "__",
            "_",
        )

    return normalized


# =====================================================================
# ENTITY LABEL NORMALIZATION
# =====================================================================

def normalize_entity_label(
    label: Any
) -> str:

    if label is None:

        return ""

    label = str(
        label
    ).strip().upper()

    if label.startswith("B-"):

        label = label[2:]

    elif label.startswith("I-"):

        label = label[2:]

    return label


# =====================================================================
# ENTITY CREATION
# =====================================================================

def make_entity(
    text: Any,
    label: Any,
    start: int = 0,
    end: int = 0,
) -> Optional[Entity]:

    if text is None:

        return None

    text = str(text).strip()

    label = normalize_entity_label(
        label
    )

    if not text or not label:

        return None

    # ---------------------------------------------------------------
    # Constructor compatibility
    # ---------------------------------------------------------------

    try:

        return Entity(
            text=text,
            label=label,
            start=start,
            end=end,
        )

    except TypeError:

        pass

    try:

        return Entity(
            text,
            label,
        )

    except TypeError:

        pass

    try:

        return Entity(
            text,
            label,
            start,
            end,
        )

    except TypeError:

        pass

    try:

        return Entity(
            label=label,
            text=text,
        )

    except Exception:

        pass

    return None


# =====================================================================
# CLEAN CRF ENTITIES - FIXED VERSION
# =====================================================================

def clean_crf_entities(
    entities: List[Entity]
) -> List[Entity]:

    """
    Clean entities extracted by CRF model.
    Removes ONLY garbage entities - DOES NOT filter valid MEDICATION or DOSAGE.
    """
    cleaned = []

    for entity in entities:

        text = entity.text.strip()

        # Skip empty
        if not text or text.isspace():
            continue

        # -----------------------------------------------------------
        # FREQUENCY - Filter garbage only
        # -----------------------------------------------------------

        if entity.label == "FREQUENCY":

            if re.match(r"^[\s|]+$", text):
                continue

            if text in ["| | |", "|||", "|", "| |"]:
                continue

            # Skip incomplete frequencies
            if text.lower() in ["twice", "once", "three", "every"]:
                continue

            # Skip frequencies that contain medication/dosage text
            garbage_indicators = [
                "Take",
                "tablet",
                "capsule",
                "mg",
                "MEQ",
                "tablets",
                "capsules",
                "TAB.",
                "CAP.",
            ]

            if any(
                indicator.lower() in text.lower()
                for indicator in garbage_indicators
            ):
                continue

        # -----------------------------------------------------------
        # SYMPTOM - Filter garbage only
        # -----------------------------------------------------------

        if entity.label == "SYMPTOM":

            if "SAMPLE PRESCRIPTION" in text.upper():
                continue

            if "DIAGNOSIS" in text.upper():
                continue

            if text.startswith("|") or text.endswith("|"):
                continue

        # -----------------------------------------------------------
        # DOSAGE - ONLY remove trailing plus signs
        # -----------------------------------------------------------

        if entity.label == "DOSAGE":
            # Only clean trailing + signs - DO NOT remove valid dosage text
            text = re.sub(r"\s*\+\s*$", "", text).strip()
            if not text:
                continue

        # -----------------------------------------------------------
        # MEDICATION - No filtering at all
        # -----------------------------------------------------------

        # MEDICATION entities are NOT filtered - they pass through unchanged

        # -----------------------------------------------------------
        # CREATE CLEANED ENTITY
        # -----------------------------------------------------------

        cleaned_entity = make_entity(
            text,
            entity.label,
        )

        if cleaned_entity is not None:
            cleaned.append(cleaned_entity)

    return cleaned


# =====================================================================
# NORMALIZE ENTITY LIST
# =====================================================================

def normalize_entity_list(
    raw_entities: Any,
    source_text: str = "",
) -> List[Entity]:

    normalized_entities = []

    # ---------------------------------------------------------------
    # DICTIONARY
    # ---------------------------------------------------------------

    if isinstance(
        raw_entities,
        dict,
    ):

        for label, values in raw_entities.items():

            if not values:

                continue

            if (
                normalize_entity_label(label)
                == "O"
            ):

                continue

            if not isinstance(
                values,
                (list, tuple, set),
            ):

                values = [values]

            for value in values:

                if not value:

                    continue

                value_string = str(
                    value
                ).strip()

                start_pos = 0
                end_pos = 0

                if source_text:

                    try:

                        start_pos = (
                            source_text.lower().find(
                                value_string.lower()
                            )
                        )

                        if start_pos >= 0:

                            end_pos = (
                                start_pos
                                + len(value_string)
                            )

                    except Exception:

                        pass

                entity = make_entity(
                    value_string,
                    label,
                    start_pos,
                    end_pos,
                )

                if entity is not None:

                    normalized_entities.append(
                        entity
                    )

    # ---------------------------------------------------------------
    # LIST
    # ---------------------------------------------------------------

    elif isinstance(
        raw_entities,
        list,
    ):

        for item in raw_entities:

            # Already Entity
            if isinstance(
                item,
                Entity,
            ):

                normalized_entities.append(
                    item
                )

                continue

            # Dictionary
            if isinstance(
                item,
                dict,
            ):

                text = (
                    item.get("text")
                    or item.get("entity")
                    or item.get("value")
                )

                label = (
                    item.get("label")
                    or item.get("entity_group")
                    or item.get("type")
                )

                start = item.get(
                    "start",
                    0,
                )

                end = item.get(
                    "end",
                    0,
                )

                entity = make_entity(
                    text,
                    label,
                    start,
                    end,
                )

                if entity is not None:

                    normalized_entities.append(
                        entity
                    )

                continue

            # Tuple
            if (
                isinstance(item, tuple)
                and len(item) >= 2
            ):

                entity = make_entity(
                    item[0],
                    item[1],
                )

                if entity is not None:

                    normalized_entities.append(
                        entity
                    )

    # ---------------------------------------------------------------
    # DEDUPLICATE
    # ---------------------------------------------------------------

    unique_entities = []

    seen = set()

    for entity in normalized_entities:

        key = (

            str(entity.label)
            .upper()
            .strip(),

            str(entity.text)
            .strip()
            .lower(),

        )

        if key not in seen:

            seen.add(key)

            unique_entities.append(
                entity
            )

    return unique_entities


# =====================================================================
# RULE-BASED MODEL
# =====================================================================

def load_rule_based_model():

    from src.ner_rule_based import RuleBasedNER

    return RuleBasedNER()


# =====================================================================
# CRF MODEL ADAPTER - FIXED
# =====================================================================

class CRFNERAdapter:

    def __init__(
        self,
        model_path: Path = None,
    ):

        if model_path is None:
            model_path = CRF_MODEL_PATH

        self.model_path = Path(model_path)
        self.model = None
        self.fallback_model = None

        print(f"🔍 CRFNERAdapter: model_path = {self.model_path}")
        print(f"🔍 CRFNERAdapter: model_path exists = {self.model_path.exists()}")

        # -----------------------------------------------------------
        # Check model
        # -----------------------------------------------------------

        if not self.model_path.exists():

            print(
                f"⚠️ CRF model not found: "
                f"{self.model_path}"
            )

            print(
                "Using Rule-Based NER."
            )

            self.fallback_model = (
                load_rule_based_model()
            )

            return

        # -----------------------------------------------------------
        # Import
        # -----------------------------------------------------------

        if ClinicalCRFNER is None:

            print(
                "⚠️ ClinicalCRFNER could not be imported."
            )

            self.fallback_model = (
                load_rule_based_model()
            )

            return

        # -----------------------------------------------------------
        # Load
        # -----------------------------------------------------------

        try:

            self.model = ClinicalCRFNER(
                model_path=str(
                    self.model_path
                )
            )

            self.model.load_model(
                str(self.model_path)
            )

            print(
                f"✅ CRF model loaded: "
                f"{self.model_path}"
            )

        except Exception as error:

            print(
                f"⚠️ CRF loading failed: {error}"
            )

            self.model = None

            self.fallback_model = (
                load_rule_based_model()
            )

    def extract_entities(
        self,
        text: str,
    ) -> List[Entity]:

        if (
            self.model is None
            and self.fallback_model is not None
        ):

            return (
                self.fallback_model
                .extract_entities(text)
            )

        try:

            raw_entities = (
                self.model.predict(text)
            )

            return normalize_entity_list(
                raw_entities,
                text,
            )

        except Exception as error:

            print(
                f"❌ CRF prediction failed: "
                f"{error}"
            )

            if self.fallback_model is not None:

                return (
                    self.fallback_model
                    .extract_entities(text)
                )

            return []


# =====================================================================
# PREDICT ADAPTER
# =====================================================================

class PredictAdapter:

    def __init__(
        self,
        model,
    ):

        self.model = model

    def extract_entities(
        self,
        text: str,
    ) -> List[Entity]:

        try:

            raw_entities = (
                self.model.predict(text)
            )

            return normalize_entity_list(
                raw_entities,
                text,
            )

        except Exception as error:

            print(
                f"Prediction failed: {error}"
            )

            return []


# =====================================================================
# RANDOM FOREST
# =====================================================================

def load_random_forest_model():

    try:

        module = importlib.import_module(
            "scripts.15_train_random_forest"
        )

    except Exception as error:

        print(
            f"⚠️ Could not import Random Forest: "
            f"{error}"
        )

        return load_rule_based_model()

    possible_class_names = [

        "RandomForestNER",

        "RandomForestModel",

        "RFNER",

    ]

    for class_name in possible_class_names:

        model_class = getattr(
            module,
            class_name,
            None,
        )

        if model_class is None:

            continue

        try:

            model = model_class()

        except TypeError:

            model = model_class

        if hasattr(
            model,
            "extract_entities",
        ):

            return model

        if hasattr(
            model,
            "predict",
        ):

            return PredictAdapter(
                model
            )

    print(
        "⚠️ Random Forest implementation "
        "not found."
    )

    return load_rule_based_model()


# =====================================================================
# BIOBERT / HUGGING FACE NER
# =====================================================================

class BioBERTNER:

    """
    Fine-tuned BioBERT token-classification model.

    Model:

        Kashaf23/clinical-prescription-biobert

    Interface:

        extract_entities(text)

    Returns:

        List[Entity]
    """

    def __init__(
        self,
        model_name: str = BIOBERT_MODEL_NAME,
    ):

        self.model_name = model_name

        print(
            "\n"
            + "=" * 70
        )

        print(
            "LOADING FINE-TUNED BIOBERT"
        )

        print(
            "=" * 70
        )

        print(
            f"Model: {self.model_name}"
        )

        print(
            f"Device: {DEVICE}"
        )

        # -----------------------------------------------------------
        # Tokenizer
        # -----------------------------------------------------------

        try:

            self.tokenizer = (
                AutoTokenizer.from_pretrained(
                    self.model_name,
                    use_fast=True,
                )
            )

        except Exception as error:

            raise RuntimeError(
                "Could not load BioBERT tokenizer "
                f"from Hugging Face model "
                f"'{self.model_name}'. "
                f"Original error: {error}"
            ) from error

        # -----------------------------------------------------------
        # Token classification model
        # -----------------------------------------------------------

        try:

            self.model = (
                AutoModelForTokenClassification
                .from_pretrained(
                    self.model_name
                )
            )

        except Exception as error:

            raise RuntimeError(
                "Could not load BioBERT token "
                "classification model from "
                f"'{self.model_name}'. "
                f"Original error: {error}"
            ) from error

        # -----------------------------------------------------------
        # Device
        # -----------------------------------------------------------

        self.model.to(
            DEVICE
        )

        self.model.eval()

        # -----------------------------------------------------------
        # Labels
        # -----------------------------------------------------------

        self.id2label = {}

        if hasattr(
            self.model.config,
            "id2label",
        ):

            self.id2label = {
                int(key): str(value)
                for key, value
                in self.model.config.id2label.items()
            }

        print(
            "Labels:"
        )

        print(
            self.id2label
        )

        print(
            "✅ Fine-tuned BioBERT loaded successfully"
        )

        print(
            "=" * 70
        )

    # -----------------------------------------------------------------
    # LABEL CLEANING
    # -----------------------------------------------------------------

    def _normalize_label(
        self,
        label: str,
    ) -> str:

        label = str(
            label
        ).strip()

        # Common Hugging Face labels
        if label.upper() in {
            "O",
            "0",
        }:

            return "O"

        label = normalize_entity_label(
            label
        )

        # -----------------------------------------------------------
        # Keep project labels
        # -----------------------------------------------------------

        allowed = {

            "MEDICATION",

            "DOSAGE",

            "FREQUENCY",

            "DURATION",

            "SYMPTOM",

        }

        if label in allowed:

            return label

        # -----------------------------------------------------------
        # Handle common alternative names
        # -----------------------------------------------------------

        aliases = {

            "DRUG": "MEDICATION",

            "MED": "MEDICATION",

            "MEDICINE": "MEDICATION",

            "DOSE": "DOSAGE",

            "DOSING": "DOSAGE",

            "FREQ": "FREQUENCY",

            "TIME": "FREQUENCY",

            "DAYS": "DURATION",

            "DURATION_TIME": "DURATION",

            "PROBLEM": "SYMPTOM",

            "SYMPTOMS": "SYMPTOM",

        }

        return aliases.get(
            label,
            label,
        )

    # -----------------------------------------------------------------
    # INFERENCE
    # -----------------------------------------------------------------

    @torch.no_grad()
    def extract_entities(
        self,
        text: str,
    ) -> List[Entity]:

        if not text or not text.strip():

            return []

        # -----------------------------------------------------------
        # Tokenization
        # -----------------------------------------------------------

        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        )

        # -----------------------------------------------------------
        # Offset mapping must not be sent to model
        # -----------------------------------------------------------

        offset_mapping = (
            encoding.pop(
                "offset_mapping"
            )
        )

        # Move tensors
        model_inputs = {

            key: value.to(DEVICE)

            for key, value
            in encoding.items()

        }

        # -----------------------------------------------------------
        # Model prediction
        # -----------------------------------------------------------

        outputs = self.model(
            **model_inputs
        )

        logits = outputs.logits

        predictions = (
            torch.argmax(
                logits,
                dim=-1,
            )
            .squeeze(0)
            .cpu()
            .tolist()
        )

        offsets = (
            offset_mapping
            .squeeze(0)
            .cpu()
            .tolist()
        )

        # -----------------------------------------------------------
        # Convert token predictions to entities
        # -----------------------------------------------------------

        entities = []

        current_label = None
        current_start = None
        current_end = None

        def flush_entity():

            nonlocal current_label
            nonlocal current_start
            nonlocal current_end

            if (
                current_label
                and current_label != "O"
                and current_start is not None
                and current_end is not None
                and current_end > current_start
            ):

                entity_text = text[
                    current_start:current_end
                ].strip()

                if entity_text:

                    entity = make_entity(
                        entity_text,
                        current_label,
                        current_start,
                        current_end,
                    )

                    if entity is not None:

                        entities.append(
                            entity
                        )

            current_label = None
            current_start = None
            current_end = None

        # -----------------------------------------------------------
        # Iterate tokens
        # -----------------------------------------------------------

        for token_index, prediction_id in enumerate(
            predictions
        ):

            if token_index >= len(offsets):

                break

            start, end = offsets[
                token_index
            ]

            # Special tokens
            if end <= start:

                continue

            if (
                start < 0
                or end > len(text)
            ):

                continue

            raw_label = self.id2label.get(
                int(prediction_id),
                "O",
            )

            raw_label = str(
                raw_label
            )

            # -------------------------------------------------------
            # Detect BIO prefix
            # -------------------------------------------------------

            upper_label = raw_label.upper()

            if upper_label.startswith(
                "B-"
            ):

                prefix = "B"

                label = upper_label[2:]

            elif upper_label.startswith(
                "I-"
            ):

                prefix = "I"

                label = upper_label[2:]

            else:

                prefix = None

                label = upper_label

            label = self._normalize_label(
                label
            )

            # -------------------------------------------------------
            # Outside
            # -------------------------------------------------------

            if label == "O":

                flush_entity()

                continue

            # -------------------------------------------------------
            # Beginning
            # -------------------------------------------------------

            if (
                prefix == "B"
                or current_label is None
                or current_label != label
            ):

                flush_entity()

                current_label = label

                current_start = start

                current_end = end

                continue

            # -------------------------------------------------------
            # Inside
            # -------------------------------------------------------

            if (
                prefix == "I"
                or (
                    current_label == label
                )
            ):

                current_end = end

        # -----------------------------------------------------------
        # Flush final entity
        # -----------------------------------------------------------

        flush_entity()

        # -----------------------------------------------------------
        # Clean
        # -----------------------------------------------------------

        entities = normalize_entity_list(
            entities,
            text,
        )

        entities = clean_crf_entities(
            entities
        )

        return entities


# =====================================================================
# LOAD BIOBERT
# =====================================================================

def load_biobert_model():

    """
    Load the user's fine-tuned BioBERT model
    directly from Hugging Face.

    No dependency on:

        scripts/14_biobert_inference.py
    """

    try:

        return BioBERTNER(
            model_name=BIOBERT_MODEL_NAME
        )

    except Exception as error:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "⚠️ BIOBERT LOADING FAILED"
        )

        print(
            "=" * 70
        )

        print(
            error
        )

        print(
            "Falling back to Rule-Based NER."
        )

        print(
            "=" * 70
        )

        return load_rule_based_model()


# =====================================================================
# LOAD SELECTED NER MODEL
# =====================================================================

def load_selected_ner_model(
    model_name: str,
):

    print(
        f"\nLoading model: {model_name}"
    )

    normalized = normalize_model_name(
        model_name
    )

    print(
        f"Normalized name: {normalized}"
    )

    # ================================================================
    # RULE BASED
    # ================================================================

    if normalized in {

        "rule_based",

        "rulebased",

        "rule_based_ner",

        "rulebasedner",

    }:

        return load_rule_based_model()

    # ================================================================
    # CRF
    # ================================================================

    if normalized in {

        "crf",

        "clinical_crf",

        "clinical_crf_ner",

        "crf_ner",

    }:

        try:

            return CRFNERAdapter()

        except Exception as error:

            print(
                f"⚠️ Failed to load CRF: {error}"
            )

            return load_rule_based_model()

    # ================================================================
    # RANDOM FOREST
    # ================================================================

    if normalized in {

        "random_forest",

        "randomforest",

        "random_forest_ner",

        "rf",

        "rf_ner",

    }:

        try:

            return load_random_forest_model()

        except Exception as error:

            print(
                f"⚠️ Failed to load Random Forest: "
                f"{error}"
            )

            return load_rule_based_model()

    # ================================================================
    # BIOBERT
    # ================================================================

    if normalized in {

        "biobert",

        "bio_bert",

        "bio_bert_ner",

        "biobert_ner",

        "clinical_biobert",

        "clinical_biobert_ner",

        "clinical_prescription_biobert",

    }:

        return load_biobert_model()

    # ================================================================
    # UNKNOWN
    # ================================================================

    print(
        f"⚠️ Unsupported model: {model_name}"
    )

    print(
        "Falling back to Rule-Based NER."
    )

    return load_rule_based_model()


# =====================================================================
# MODEL METRICS
# =====================================================================

def get_model_metrics(
    model_information: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:

    metrics = model_information.get(
        "metrics"
    )

    if isinstance(
        metrics,
        dict,
    ):

        return metrics

    metrics = model_information.get(
        "selected_model_metrics"
    )

    if isinstance(
        metrics,
        dict,
    ):

        return metrics

    # ---------------------------------------------------------------
    # Evaluation results
    # ---------------------------------------------------------------

    if EVALUATION_RESULTS_PATH.exists():

        try:

            evaluation_data = (
                load_json_file(
                    EVALUATION_RESULTS_PATH
                )
            )

            # -------------------------------------------------------
            # List
            # -------------------------------------------------------

            if isinstance(
                evaluation_data,
                list,
            ):

                for item in evaluation_data:

                    if not isinstance(
                        item,
                        dict,
                    ):

                        continue

                    candidate_name = (
                        item.get("model")
                        or item.get("name")
                    )

                    if candidate_name is None:

                        continue

                    if (
                        normalize_model_name(
                            candidate_name
                        )
                        ==
                        normalize_model_name(
                            model_name
                        )
                    ):

                        return item

            # -------------------------------------------------------
            # Dictionary
            # -------------------------------------------------------

            if isinstance(
                evaluation_data,
                dict,
            ):

                results = (
                    evaluation_data.get(
                        "results",
                        [],
                    )
                )

                if isinstance(
                    results,
                    list,
                ):

                    for item in results:

                        if not isinstance(
                            item,
                            dict,
                        ):

                            continue

                        candidate_name = (
                            item.get("model")
                            or item.get("name")
                        )

                        if candidate_name is None:

                            continue

                        if (
                            normalize_model_name(
                                candidate_name
                            )
                            ==
                            normalize_model_name(
                                model_name
                            )
                        ):

                            return item

        except Exception:

            pass

    return {}


# =====================================================================
# OCR
# =====================================================================

def process_input(
    text: Optional[str],
    image: Optional[Image.Image],
):

    """
    Process text or image.
    """

    if image is not None:

        ocr_result = (
            ocr_module.extract_text(
                image
            )
        )

        source_text = str(
            ocr_result.text
            or ""
        )

        confidence = float(
            ocr_result.mean_confidence
            or 0.0
        )

        return (

            source_text,

            True,

            confidence,

            confidence
            < OCR_CONFIDENCE_WARNING_THRESHOLD,

        )

    if text is not None:

        source_text = str(
            text
        ).strip()

        if not source_text:

            raise ValueError(
                "Clinical text cannot be empty."
            )

        return (

            source_text,

            False,

            None,

            False,

        )

    raise ValueError(
        "Provide either `text` or `image`."
    )


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def run_pipeline(
    text: Optional[str] = None,
    image: Optional[Image.Image] = None,
) -> PipelineResult:

    """
    Run complete clinical prescription pipeline.
    """

    # ================================================================
    # STEP 1 — INPUT / OCR
    # ================================================================

    (
        source_text,
        used_ocr,
        ocr_confidence,
        low_conf_warning,
    ) = process_input(
        text=text,
        image=image,
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CLINICAL PRESCRIPTION PIPELINE"
    )

    print(
        "=" * 70
    )

    print(
        f"Input length: {len(source_text)} characters"
    )

    # ================================================================
    # STEP 1.5 — PREPROCESS TEXT (FIX FOR DIFFERENT FORMATS - NO REGEX ERRORS)
    # ================================================================

    source_text = preprocess_prescription_text(source_text)
    print(f"📝 Preprocessed text: {source_text[:100]}..." if len(source_text) > 100 else f"📝 Preprocessed text: {source_text}")

    # ================================================================
    # STEP 2 — MODEL SELECTION
    # ================================================================

    try:

        model_information = (
            get_selected_model_information()
        )

        model_name = (
            extract_model_name(
                model_information
            )
        )

    except Exception as error:

        print(
            f"⚠️ Model selection failed: {error}"
        )

        model_name = "Rule-Based"

        model_information = {

            "selected_model":
                "Rule-Based",

            "metrics": {},

        }

    print(
        f"🎯 Selected NER model: {model_name}"
    )

    # ================================================================
    # STEP 3 — LOAD MODEL
    # ================================================================

    ner_model = (
        load_selected_ner_model(
            model_name
        )
    )

    # ================================================================
    # STEP 4 — ENTITY EXTRACTION
    # ================================================================

    if not hasattr(
        ner_model,
        "extract_entities",
    ):

        print(
            "⚠️ Selected model does not "
            "provide extract_entities()."
        )

        print(
            "Using Rule-Based NER."
        )

        ner_model = (
            load_rule_based_model()
        )

    raw_entities = (
        ner_model.extract_entities(
            source_text
        )
    )

    # DEBUG: Print raw entities from model
    print("\n🔍 RAW ENTITIES FROM MODEL:")
    if isinstance(raw_entities, dict):
        for label, values in raw_entities.items():
            print(f"   {label}: {values}")
    elif isinstance(raw_entities, list):
        for entity in raw_entities:
            print(f"   {entity.label}: {entity.text}")
    else:
        print(f"   {raw_entities}")

    # ================================================================
    # STEP 4.1 — NORMALIZE
    # ================================================================

    entities = normalize_entity_list(
        raw_entities,
        source_text,
    )

    print(
        f"🔎 Initial entities: "
        f"{len(entities)}"
    )

    # ================================================================
    # STEP 4.2 — CLEAN
    # ================================================================

    entities = clean_crf_entities(
        entities
    )

    print(
        f"🧹 After NER cleaning: "
        f"{len(entities)}"
    )

    # ================================================================
    # STEP 4.5 — PRINTED PRESCRIPTION
    # ================================================================

    if (
        POST_PROCESSOR_AVAILABLE
        and post_process_printed_prescription
        is not None
    ):

        try:

            if is_printed_prescription(
                source_text
            ):

                print(
                    "🔧 Printed prescription "
                    "detected."
                )

                table_entities = (
                    post_process_printed_prescription(
                        source_text
                    )
                )

                entities = merge_entities(
                    entities,
                    table_entities,
                )

                print(
                    "✅ Post-processing complete: "
                    f"{len(entities)} entities"
                )

            else:

                print(
                    "ℹ️ Not detected as printed "
                    "prescription table."
                )

        except Exception as error:

            print(
                f"⚠️ Post-processing failed: "
                f"{error}"
            )

    # ================================================================
    # STEP 4.6 — FREQUENCIES
    # ================================================================

    if (
        POST_PROCESSOR_AVAILABLE
        and extract_frequencies_from_text
        is not None
    ):

        try:

            extracted_freqs = (
                extract_frequencies_from_text(
                    source_text
                )
            )

            for freq in extracted_freqs:

                if not freq:

                    continue

                if len(freq) <= 1:

                    continue

                if freq.lower() in [

                    "twice",

                    "once",

                    "three",

                    "every",

                ]:

                    continue

                exists = any(

                    entity.label
                    == "FREQUENCY"
                    and entity.text.lower()
                    == freq.lower()

                    for entity in entities

                )

                if not exists:

                    entity = make_entity(
                        freq,
                        "FREQUENCY",
                    )

                    if entity is not None:

                        entities.append(
                            entity
                        )

        except Exception as error:

            print(
                f"⚠️ Frequency extraction failed: "
                f"{error}"
            )

    # ================================================================
    # STEP 4.6 — DURATIONS
    # ================================================================

    if (
        POST_PROCESSOR_AVAILABLE
        and extract_durations_from_text
        is not None
    ):

        try:

            extracted_durations = (
                extract_durations_from_text(
                    source_text
                )
            )

            for duration in extracted_durations:

                if not duration:

                    continue

                if len(duration) <= 1:

                    continue

                exists = any(

                    entity.label
                    == "DURATION"
                    and entity.text.lower()
                    == duration.lower()

                    for entity in entities

                )

                if not exists:

                    entity = make_entity(
                        duration,
                        "DURATION",
                    )

                    if entity is not None:

                        entities.append(
                            entity
                        )

        except Exception as error:

            print(
                f"⚠️ Duration extraction failed: "
                f"{error}"
            )

    # ================================================================
    # STEP 4.7 — FINAL CLEANING
    # ================================================================

    if (
        POST_PROCESSOR_AVAILABLE
        and clean_post_processor_entities
        is not None
    ):

        try:

            entities = (
                clean_post_processor_entities(
                    entities
                )
            )

        except Exception as error:

            print(
                f"⚠️ Final entity cleaning failed: "
                f"{error}"
            )

    # ================================================================
    # FINAL DEDUPLICATION
    # ================================================================

    entities = normalize_entity_list(
        entities,
        source_text,
    )

    print(
        f"✅ Final entities: "
        f"{len(entities)}"
    )

    # ================================================================
    # PRINT ENTITIES
    # ================================================================

    for entity in entities:

        print(
            f"   • {entity.label}: "
            f"{entity.text}"
        )

    # ================================================================
    # STEP 5 — COMPLETENESS
    # ================================================================

    completeness = (
        check_completeness(
            entities
        )
    )

    # ================================================================
    # STEP 6 — SUMMARY
    # ================================================================

    summary = summarize(
        source_text,
        entities,
    )

    # ================================================================
    # STEP 7 — METRICS
    # ================================================================

    model_metrics = (
        get_model_metrics(
            model_information,
            model_name,
        )
    )

    # ================================================================
    # STEP 8 — RETURN
    # ================================================================

    return PipelineResult(

        source_text=source_text,

        used_ocr=used_ocr,

        ocr_confidence=ocr_confidence,

        ocr_low_confidence_warning=(
            low_conf_warning
        ),

        entities=entities,

        completeness=completeness,

        summary=summary,

        model_used=str(
            model_name
        ),

        model_metrics=model_metrics,

    )


# =====================================================================
# COMMAND LINE TEST
# =====================================================================

if __name__ == "__main__":

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CLINICAL PRESCRIPTION PIPELINE TEST"
    )

    print(
        "=" * 70
    )

    try:

        result = run_pipeline(

            text=(

                "Patient reports severe chest pain "
                "for two days. "
                "History of hypertension and diabetes. "
                "Currently taking Metformin 500 mg "
                "twice daily for 7 days."

            )

        )

        print(
            "\nModel used:"
        )

        print(
            result.model_used
        )

        print(
            "\nModel metrics:"
        )

        print(
            json.dumps(
                result.model_metrics,
                indent=2,
                default=str,
            )
        )

        print(
            "\nEntities:"
        )

        for entity in result.entities:

            print(
                f"  - {entity.label}: "
                f"{entity.text}"
            )

        print(
            "\nSummary:"
        )

        print(
            result.summary
        )

        print(
            "\nMissing fields:"
        )

        print(
            result.completeness.missing
        )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "PIPELINE TEST COMPLETED"
        )

        print(
            "=" * 70
        )

    except Exception as error:

        print(
            "\nPIPELINE ERROR:"
        )

        print(
            error
        )

        raise