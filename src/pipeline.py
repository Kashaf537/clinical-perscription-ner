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
    Clean CRF Entities (remove garbage)
        ↓
    Post-Processing (for printed prescriptions)
        ↓
    Extract Frequencies & Durations (ALL text)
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

The selected model is determined automatically from:

    models/evaluation_results.json
    models/best_model.json

Important:
------------
All NER implementations are normalized to the same interface:

    extract_entities(text) -> List[Entity]

This allows the rest of the application to remain model-independent.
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

from PIL import Image


# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# PROJECT IMPORTS
# =====================================================================

# Import Entity class to check its constructor
from src.ner_rule_based import Entity
from src.completeness import (
    check_completeness,
    CompletenessReport,
)
from src.summarizer import summarize
from src import ocr as ocr_module
from src.crf_ner import ClinicalCRFNER  # Single source of truth


# =====================================================================
# IMPORT POST-PROCESSOR WITH PROPER PATH HANDLING
# =====================================================================

POST_PROCESSOR_AVAILABLE = False
post_process_printed_prescription = None
merge_entities = None
is_printed_prescription = None
clean_post_processor_entities = None
extract_frequencies_from_text = None
extract_durations_from_text = None

try:
    # Try absolute import first
    from src.prescription_post_processor import (
        post_process_printed_prescription as _post_process,
        merge_entities as _merge,
        is_printed_prescription as _is_printed,
        clean_entities as _clean_entities,
        extract_frequencies_from_text as _extract_freq,
        extract_durations_from_text as _extract_dur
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
        # Try relative import
        from prescription_post_processor import (
            post_process_printed_prescription as _post_process,
            merge_entities as _merge,
            is_printed_prescription as _is_printed,
            clean_entities as _clean_entities,
            extract_frequencies_from_text as _extract_freq,
            extract_durations_from_text as _extract_dur
        )
        post_process_printed_prescription = _post_process
        merge_entities = _merge
        is_printed_prescription = _is_printed
        clean_post_processor_entities = _clean_entities
        extract_frequencies_from_text = _extract_freq
        extract_durations_from_text = _extract_dur
        POST_PROCESSOR_AVAILABLE = True
        print("✅ Prescription post-processor loaded successfully (relative)")
    except ImportError as e:
        print(f"⚠️ Prescription post-processor not available: {e}")
        print("   Install it at src/prescription_post_processor.py")


# =====================================================================
# PATHS
# =====================================================================

MODELS_DIR = PROJECT_ROOT / "models"

EVALUATION_RESULTS_PATH = (
    MODELS_DIR / "evaluation_results.json"
)

BEST_MODEL_PATH = (
    MODELS_DIR / "best_model.json"
)

CRF_MODEL_PATHS = [
    MODELS_DIR / "crf_model.pkl",
    MODELS_DIR / "crf_advanced.pkl",
]

# Find the first existing CRF model
CRF_MODEL_PATH = None
for path in CRF_MODEL_PATHS:
    if path.exists():
        CRF_MODEL_PATH = path
        break

# If none exists, use the default
if CRF_MODEL_PATH is None:
    CRF_MODEL_PATH = MODELS_DIR / "crf_model.pkl"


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

    # ---------------------------------------------------------------
    # Model information
    # ---------------------------------------------------------------

    model_used: str

    model_metrics: Dict[str, Any]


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
    Load the automatically selected NER model.

    If best_model.json does not exist, the automatic selector
    is executed using evaluation_results.json.
    """

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # Create best_model.json when necessary.
    # ---------------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        try:

            from src.model_selector import (
                AutomaticModelSelector
            )

            selector = AutomaticModelSelector(
                selection_path=str(
                    BEST_MODEL_PATH
                ),
            )

            selector.run()

        except Exception as error:

            print(f"Warning: Automatic model selection failed: {error}")
            print("Falling back to Rule-Based NER")
            
            # Create a default best_model.json
            default_data = {
                "selected_model": "Rule-Based",
                "selection_reason": "Fallback due to selection failure",
                "metrics": {
                    "model": "Rule-Based",
                    "precision": 0.0,
                    "recall": 0.0,
                    "micro_f1": 0.0,
                    "macro_f1": 0.0,
                    "latency": 0.0,
                }
            }
            
            with open(BEST_MODEL_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_data, f, indent=4)

    # ---------------------------------------------------------------
    # Verify selection file.
    # ---------------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            "models/best_model.json was not created "
            "by the automatic model selector."
        )

    # ---------------------------------------------------------------
    # Load selection.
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
    Extract the selected model name from best_model.json.

    Supports multiple possible JSON structures.
    """

    candidates = [
        model_information.get("selected_model"),
        model_information.get("best_model"),
        model_information.get("model"),
        model_information.get("name"),
    ]

    for candidate in candidates:

        if candidate is not None:

            candidate_string = str(
                candidate
            ).strip()

            if candidate_string:

                return candidate_string

    # Default fallback
    print("Warning: Could not extract model name from best_model.json")
    print("Falling back to Rule-Based NER")
    return "Rule-Based"


# =====================================================================
# MODEL NAME NORMALIZATION
# =====================================================================

def normalize_model_name(
    model_name: str
) -> str:
    """
    Normalize model names so that different naming conventions
    map to the same implementation.
    """

    normalized = (
        str(model_name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    # Remove common separators.
    normalized = normalized.replace(
        "__",
        "_",
    )

    return normalized


# =====================================================================
# ENTITY NORMALIZATION
# =====================================================================

def normalize_entity_label(
    label: Any
) -> str:
    """
    Normalize NER labels.

    Examples:

        B-MEDICATION -> MEDICATION
        I-MEDICATION -> MEDICATION
        medication   -> MEDICATION
    """

    if label is None:
        return ""

    label = str(label).strip().upper()

    if label.startswith("B-"):
        label = label[2:]

    elif label.startswith("I-"):
        label = label[2:]

    return label


# =====================================================================
# CREATE ENTITY
# =====================================================================

def make_entity(
    text: Any,
    label: Any,
    start: int = 0,
    end: int = 0
) -> Optional[Entity]:
    """
    Safely construct the project's Entity object.
    
    Handles different Entity constructor signatures:
        - Entity(text, label)
        - Entity(text, label, start, end)
        - Entity(label=..., text=..., start=..., end=...)
    """
    
    if text is None:
        return None

    text = str(text).strip()
    label = normalize_entity_label(label)

    if not text or not label:
        return None

    # Try different constructor signatures
    try:
        # Try with all parameters
        return Entity(text=text, label=label, start=start, end=end)
    except TypeError:
        try:
            # Try positional: (text, label)
            return Entity(text, label)
        except TypeError:
            try:
                # Try positional: (text, label, start, end)
                return Entity(text, label, start, end)
            except Exception:
                try:
                    # Try with label first
                    return Entity(label=label, text=text)
                except Exception:
                    # Last resort - try to inspect the Entity class
                    import inspect
                    sig = inspect.signature(Entity.__init__)
                    params = list(sig.parameters.keys())
                    
                    # Try to match based on parameters
                    if 'text' in params and 'label' in params:
                        kwargs = {}
                        if 'text' in params:
                            kwargs['text'] = text
                        if 'label' in params:
                            kwargs['label'] = label
                        if 'start' in params:
                            kwargs['start'] = start
                        if 'end' in params:
                            kwargs['end'] = end
                        return Entity(**kwargs)
                    else:
                        # Fallback to positional
                        return Entity(text, label)
    return None


# =====================================================================
# CLEAN CRF ENTITIES
# =====================================================================

def clean_crf_entities(entities: List[Entity]) -> List[Entity]:
    """
    Clean entities extracted by CRF model.
    Removes garbage and fixes common issues.
    """
    cleaned = []
    
    for entity in entities:
        text = entity.text.strip()
        
        # Skip garbage FREQUENCY entities
        if entity.label == "FREQUENCY":
            # Skip if it's just pipes or garbage
            if re.match(r'^[\s|]+$', text):
                continue
            if text in ['| | |', '|||', '|', '| |']:
                continue
            
            # Skip frequencies that contain medication/dosage text (garbage)
            garbage_indicators = ['Take', 'tablet', 'capsule', 'mg', 'MEQ', 'tablets', 'capsules', 'TAB.', 'CAP.']
            if any(indicator in text for indicator in garbage_indicators):
                continue
            
            # Skip incomplete frequencies
            if text.lower() in ['twice', 'once', 'three', 'every']:
                continue
        
        # Skip garbage SYMPTOM entities
        if entity.label == "SYMPTOM":
            if 'SAMPLE PRESCRIPTION' in text or 'Diagnosis' in text:
                continue
            if text.startswith('|') or text.endswith('|'):
                continue
        
        # Clean DOSAGE entities - remove trailing + and row numbers
        if entity.label == "DOSAGE":
            # Remove trailing plus signs and extra spaces
            text = re.sub(r'\s*\+\s*$', '', text).strip()
            # Remove row number patterns like "30 days 2)"
            text = re.sub(r'\d+\s*days?\s*[)]', '', text, flags=re.IGNORECASE).strip()
            # Remove standalone row numbers
            text = re.sub(r'^\d+[)]$', '', text).strip()
            if not text:
                continue
        
        # Skip empty or whitespace-only entities
        if not text or text.isspace():
            continue
        
        # Create cleaned entity
        cleaned.append(make_entity(text, entity.label))
    
    return cleaned


# =====================================================================
# NORMALIZE ENTITY LIST
# =====================================================================

def normalize_entity_list(raw_entities: Any, source_text: str = "") -> List[Entity]:
    """
    Convert different NER output formats into List[Entity].
    
    Supported input formats:
        - Dict: {"MEDICATION": ["Metformin"], "DOSAGE": ["500mg"]}
        - List of Entity objects
        - List of dicts: [{"text": "Metformin", "label": "MEDICATION"}]
        - List of tuples: [("Metformin", "MEDICATION")]
    """
    
    normalized_entities: List[Entity] = []
    
    # Debug: Print what we received
    if isinstance(raw_entities, dict):
        print(f"🔍 normalize_entity_list: Processing dict with keys: {list(raw_entities.keys())}")
    
    # -----------------------------------------------------------------
    # CASE 1: Dictionary with entity types as keys (CRF output format)
    # {
    #     "MEDICATION": ["Metformin"],
    #     "DOSAGE": ["500mg"],
    #     "FREQUENCY": ["twice daily"]
    # }
    # -----------------------------------------------------------------
    
    if isinstance(raw_entities, dict):
        for label, values in raw_entities.items():
            # Skip empty values
            if not values:
                continue
            
            # Skip 'O' label
            if normalize_entity_label(label) == "O":
                continue
                
            # Handle both single values and lists
            if not isinstance(values, (list, tuple, set)):
                values = [values]
            
            for value in values:
                if value:
                    # Try to find the entity in the source text to get start/end
                    start_pos = 0
                    end_pos = 0
                    if source_text:
                        # Find the entity in the text
                        value_str = str(value).strip()
                        try:
                            start_pos = source_text.lower().find(value_str.lower())
                            if start_pos >= 0:
                                end_pos = start_pos + len(value_str)
                        except:
                            pass
                    
                    entity = make_entity(value, label, start_pos, end_pos)
                    if entity is not None:
                        normalized_entities.append(entity)
        
        # Return early if we found entities
        if normalized_entities:
            return normalized_entities
    
    # -----------------------------------------------------------------
    # CASE 2: List of Entity objects or dicts
    # -----------------------------------------------------------------
    
    if isinstance(raw_entities, list):
        for item in raw_entities:
            # If it's already an Entity object
            if isinstance(item, Entity):
                normalized_entities.append(item)
                continue
            
            # If it's a dict
            if isinstance(item, dict):
                text = item.get("text") or item.get("entity") or item.get("value")
                label = item.get("label") or item.get("entity_group") or item.get("type")
                start = item.get("start", 0)
                end = item.get("end", 0)
                entity = make_entity(text, label, start, end)
                if entity is not None:
                    normalized_entities.append(entity)
                continue
            
            # If it's a tuple
            if isinstance(item, tuple) and len(item) >= 2:
                entity = make_entity(item[0], item[1])
                if entity is not None:
                    normalized_entities.append(entity)
    
    # -----------------------------------------------------------------
    # Deduplicate while preserving order
    # -----------------------------------------------------------------
    
    unique_entities = []
    seen = set()
    
    for entity in normalized_entities:
        key = (
            str(entity.label).upper().strip(),
            str(entity.text).strip().lower(),
        )
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)
    
    return unique_entities


# =====================================================================
# RULE-BASED MODEL
# =====================================================================

def load_rule_based_model():
    """
    Load the project's RuleBasedNER implementation.
    """

    from src.ner_rule_based import RuleBasedNER

    return RuleBasedNER()


# =====================================================================
# CRF MODEL ADAPTER
# =====================================================================

class CRFNERAdapter:
    """
    Adapter around the project's actual ClinicalCRFNER class.

    The existing implementation exposes:

        predict(text)

    and returns:

        {
            "MEDICATION": [...],
            "DOSAGE": [...]
        }

    The rest of the application expects:

        extract_entities(text)

    returning List[Entity].

    This adapter bridges those two interfaces.
    """

    def __init__(self, model_path: Path = None):
        if model_path is None:
            model_path = CRF_MODEL_PATH
            
        self.model_path = Path(model_path)
        self.fallback_model = None
        self.model = None

        # -------------------------------------------------------------
        # Try to load CRF model from src (single source of truth)
        # -------------------------------------------------------------
        
        try:
            from src.crf_ner import ClinicalCRFNER
            
            self.model = ClinicalCRFNER(
                model_path=str(self.model_path)
            )
            
            # Load trained CRF model
            if not self.model_path.exists():
                print(f"Warning: CRF model not found at {self.model_path}")
                print("Falling back to Rule-Based NER")
                from src.ner_rule_based import RuleBasedNER
                self.model = None
                self.fallback_model = RuleBasedNER()
                return
            
            try:
                self.model.load_model(str(self.model_path))
                self.fallback_model = None
                print(f"✅ CRF model loaded successfully from {self.model_path}")
            except Exception as error:
                print(f"Warning: CRF model could not be loaded: {error}")
                print("Falling back to Rule-Based NER")
                from src.ner_rule_based import RuleBasedNER
                self.model = None
                self.fallback_model = RuleBasedNER()
                
        except ImportError as e:
            print(f"Warning: Could not import ClinicalCRFNER: {e}")
            print("Falling back to Rule-Based NER")
            from src.ner_rule_based import RuleBasedNER
            self.model = None
            self.fallback_model = RuleBasedNER()

    def extract_entities(self, text: str) -> List[Entity]:
        """
        Run CRF prediction and convert to Entity objects.
        
        CRF returns dict like:
            {'MEDICATION': ['Metformin'], 'DOSAGE': ['500mg'], 'FREQUENCY': ['twice daily']}
        
        We convert directly to Entity objects.
        """
        
        # Use fallback if CRF not available
        if self.model is None and self.fallback_model is not None:
            print("Using fallback Rule-Based NER")
            return self.fallback_model.extract_entities(text)

        try:
            # Get raw entities from CRF
            raw_entities = self.model.predict(text)
            
            # Debug: Check what we got
            print(f"🔍 CRF raw entities: {raw_entities}")
            
            # CRF returns dict like {'MEDICATION': ['Metformin'], ...}
            # Convert directly to Entity objects
            entities = []
            for label, values in raw_entities.items():
                if not values:
                    continue
                # Skip 'O' label if present
                if normalize_entity_label(label) == "O":
                    continue
                # Handle both single values and lists
                if not isinstance(values, list):
                    values = [values]
                for value in values:
                    if value:
                        # Find the entity in the text to get start/end positions
                        value_str = str(value).strip()
                        start_pos = 0
                        end_pos = 0
                        try:
                            # Try to find the entity in the text
                            start_pos = text.lower().find(value_str.lower())
                            if start_pos >= 0:
                                end_pos = start_pos + len(value_str)
                        except:
                            pass
                        
                        # Create Entity with proper constructor
                        entity = make_entity(value_str, label, start_pos, end_pos)
                        if entity is not None:
                            entities.append(entity)
            
            print(f"✅ CRF extracted {len(entities)} entities")
            for entity in entities:
                print(f"   - {entity.label}: {entity.text}")
            
            return entities
            
        except Exception as e:
            print(f"❌ CRF prediction failed: {e}")
            import traceback
            traceback.print_exc()
            print("Using fallback Rule-Based NER")
            if self.fallback_model is not None:
                return self.fallback_model.extract_entities(text)
            return []


# =====================================================================
# RANDOM FOREST MODEL
# =====================================================================

def load_random_forest_model():
    """
    Load RandomForestNER.

    The project contains:

        scripts/15_train_random_forest.py

    Python cannot use a normal import such as:

        from scripts.15_train_random_forest import ...

    because the module name begins with a number.

    Therefore importlib is used.
    """

    try:

        module = importlib.import_module(
            "scripts.15_train_random_forest"
        )

    except Exception as error:

        print(f"Warning: Could not import Random Forest: {error}")
        return load_rule_based_model()

    # ---------------------------------------------------------------
    # Find the actual Random Forest class.
    # ---------------------------------------------------------------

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

        if model_class is not None:

            try:

                model = model_class()

            except TypeError:

                model = model_class

            # -------------------------------------------------------
            # If it already has extract_entities(), use it.
            # -------------------------------------------------------

            if hasattr(
                model,
                "extract_entities",
            ):

                return model

            # -------------------------------------------------------
            # Otherwise wrap predict() if available.
            # -------------------------------------------------------

            if hasattr(
                model,
                "predict",
            ):

                return PredictAdapter(
                    model
                )

    print("Warning: Random Forest implementation not found")
    return load_rule_based_model()


# =====================================================================
# PREDICT ADAPTER
# =====================================================================

class PredictAdapter:
    """
    Generic adapter for models exposing:

        predict(text)

    instead of:

        extract_entities(text)
    """

    def __init__(
        self,
        model
    ):

        self.model = model

    def extract_entities(
        self,
        text: str
    ) -> List[Entity]:

        try:
            raw_entities = self.model.predict(
                text
            )

            return normalize_entity_list(
                raw_entities,
                text
            )
        except Exception as e:
            print(f"Prediction failed: {e}")
            return []


# =====================================================================
# BIOBERT MODEL
# =====================================================================

def load_biobert_model():
    """
    Load BioBERTNER from:

        scripts/14_biobert_inference.py

    Because the filename begins with a number, importlib is used.
    """

    try:

        module = importlib.import_module(
            "scripts.14_biobert_inference"
        )

    except Exception as error:

        print(f"Warning: Could not import BioBERT: {error}")
        return load_rule_based_model()

    # ---------------------------------------------------------------
    # Actual class expected from the user's project.
    # ---------------------------------------------------------------

    model_class = getattr(
        module,
        "BioBERTNER",
        None,
    )

    if model_class is None:

        print("Warning: BioBERTNER class not found")
        return load_rule_based_model()

    # ---------------------------------------------------------------
    # Instantiate.
    # ---------------------------------------------------------------

    try:

        model = model_class()

    except TypeError as error:

        print(f"Warning: Could not instantiate BioBERTNER: {error}")
        return load_rule_based_model()

    # ---------------------------------------------------------------
    # Preferred interface.
    # ---------------------------------------------------------------

    if hasattr(
        model,
        "extract_entities",
    ):

        return model

    # ---------------------------------------------------------------
    # Predict adapter.
    # ---------------------------------------------------------------

    if hasattr(
        model,
        "predict",
    ):

        return PredictAdapter(
            model
        )

    print("Warning: BioBERTNER does not provide required methods")
    return load_rule_based_model()


# =====================================================================
# LOAD SELECTED MODEL
# =====================================================================

def load_selected_ner_model(
    model_name: str
):
    """
    Load the model automatically selected by the evaluation system.
    """

    print(f"Loading model: {model_name}")
    normalized = normalize_model_name(
        model_name
    )
    print(f"Normalized name: {normalized}")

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
        except Exception as e:
            print(f"Warning: Failed to load CRF: {e}")
            print("Falling back to Rule-Based NER")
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
        except Exception as e:
            print(f"Warning: Failed to load Random Forest: {e}")
            print("Falling back to Rule-Based NER")
            return load_rule_based_model()


    # ================================================================
    # BIOBERT
    # ================================================================

    if normalized in {
        "biobert",
        "bio_bert",
        "bio_bert_ner",
        "biobert_ner",
    }:

        try:
            return load_biobert_model()
        except Exception as e:
            print(f"Warning: Failed to load BioBERT: {e}")
            print("Falling back to Rule-Based NER")
            return load_rule_based_model()


    # ================================================================
    # UNKNOWN - Fallback to Rule-Based
    # ================================================================

    print(f"Warning: Unsupported model: {model_name}")
    print("Falling back to Rule-Based NER")
    return load_rule_based_model()


# =====================================================================
# MODEL METRICS
# =====================================================================

def get_model_metrics(
    model_information: Dict[str, Any],
    model_name: str
) -> Dict[str, Any]:
    """
    Retrieve evaluation metrics for the selected model.

    Handles several possible evaluation JSON structures.
    """

    # ---------------------------------------------------------------
    # Direct metrics in best_model.json.
    # ---------------------------------------------------------------

    metrics = model_information.get(
        "metrics"
    )

    if isinstance(
        metrics,
        dict,
    ):

        return metrics


    # ---------------------------------------------------------------
    # Sometimes metrics are stored as:
    #
    # "selected_model_metrics"
    # ---------------------------------------------------------------

    metrics = model_information.get(
        "selected_model_metrics"
    )

    if isinstance(
        metrics,
        dict,
    ):

        return metrics


    # ---------------------------------------------------------------
    # Try evaluation_results.json.
    # ---------------------------------------------------------------

    if EVALUATION_RESULTS_PATH.exists():

        try:

            evaluation_data = load_json_file(
                EVALUATION_RESULTS_PATH
            )

            # -------------------------------------------------------
            # List format.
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

                    if normalize_model_name(
                        candidate_name
                    ) == normalize_model_name(
                        model_name
                    ):

                        return item

            # -------------------------------------------------------
            # Dictionary containing results.
            # -------------------------------------------------------

            if isinstance(
                evaluation_data,
                dict,
            ):

                results = evaluation_data.get(
                    "results",
                    []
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

                        if normalize_model_name(
                            candidate_name
                        ) == normalize_model_name(
                            model_name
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
    image: Optional[Image.Image]
):
    """
    Process text or image input.

    Returns:

        source_text
        used_ocr
        ocr_confidence
        low_confidence_warning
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
    Run the complete clinical prescription pipeline.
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


    # ================================================================
    # STEP 2 — AUTOMATIC MODEL SELECTION
    # ================================================================

    try:
        model_information = (
            get_selected_model_information()
        )

        model_name = extract_model_name(
            model_information
        )
    except Exception as e:
        print(f"Warning: Model selection failed: {e}")
        print("Using Rule-Based NER as fallback")
        model_name = "Rule-Based"
        model_information = {
            "selected_model": "Rule-Based",
            "metrics": {}
        }


    # ================================================================
    # STEP 3 — LOAD SELECTED MODEL
    # ================================================================

    ner_model = load_selected_ner_model(
        model_name
    )


    # ================================================================
    # STEP 4 — ENTITY EXTRACTION (CRF Model)
    # ================================================================

    if not hasattr(
        ner_model,
        "extract_entities",
    ):

        print(f"Warning: Selected model {model_name} does not provide extract_entities()")
        print("Using Rule-Based NER as fallback")
        from src.ner_rule_based import RuleBasedNER
        ner_model = RuleBasedNER()

    # Extract entities using the NER model (CRF)
    raw_entities = (
        ner_model.extract_entities(
            source_text
        )
    )

    # Normalize entities with source text for position info
    entities = normalize_entity_list(
        raw_entities,
        source_text
    )

    # If still no entities and raw_entities is a dict, try direct conversion
    if not entities and isinstance(raw_entities, dict):
        print("🔄 Attempting direct conversion from dict to Entity objects")
        for label, values in raw_entities.items():
            if not values:
                continue
            if normalize_entity_label(label) == "O":
                continue
            if not isinstance(values, list):
                values = [values]
            for value in values:
                if value:
                    # Find position in text
                    value_str = str(value).strip()
                    start_pos = 0
                    end_pos = 0
                    try:
                        start_pos = source_text.lower().find(value_str.lower())
                        if start_pos >= 0:
                            end_pos = start_pos + len(value_str)
                    except:
                        pass
                    
                    entity = make_entity(value_str, label, start_pos, end_pos)
                    if entity is not None:
                        entities.append(entity)
        print(f"   Direct conversion found {len(entities)} entities")

    # ================================================================
    # STEP 4.2 — CLEAN CRF ENTITIES (Remove garbage)
    # ================================================================

    entities = clean_crf_entities(entities)
    print(f"🧹 After cleaning CRF entities: {len(entities)} entities")

    # ================================================================
    # STEP 4.5 — POST-PROCESSING FOR PRINTED PRESCRIPTIONS
    # ================================================================
    #
    # This handles table-formatted OCR output that the CRF model
    # struggles with (TAB., CAP., - , Tot: patterns).
    #
    # The post-processor extracts:
    #   - Medications from "TAB.", "CAP." rows
    #   - Dosages from patterns like "10MG"
    #   - Frequencies from "Morning", "Night", "After Food"
    #   - Durations from "8 Days", "3 Days"
    #   - Symptoms from "* FEVER WITH CHILLS"
    #   - Diagnosis from "Diagnosis: MALARIA"
    #
    # ================================================================

    if POST_PROCESSOR_AVAILABLE and post_process_printed_prescription is not None:
        # Check if this is a printed prescription with table format
        if is_printed_prescription(source_text):
            print("🔧 Detected printed prescription format - applying post-processing...")
            print(f"   Before post-processing: {len(entities)} entities")
            
            try:
                # Extract additional entities from the table format
                table_entities = post_process_printed_prescription(source_text)
                
                # Merge with existing entities (avoid duplicates)
                entities = merge_entities(entities, table_entities)
                
                print(f"✅ Post-processing complete: {len(entities)} total entities")
                
                # Show what was added
                if table_entities:
                    print("\n   Entities added by post-processor:")
                    added_labels = {}
                    for entity in table_entities:
                        if entity.label not in added_labels:
                            added_labels[entity.label] = []
                        if entity.text not in added_labels[entity.label]:
                            added_labels[entity.label].append(entity.text)
                    
                    for label, values in added_labels.items():
                        print(f"      {label}: {', '.join(values[:5])}{'...' if len(values) > 5 else ''}")
                
            except Exception as e:
                print(f"⚠️ Post-processing failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"ℹ️ Text does not appear to be a printed prescription table format.")
            print(f"   Using only CRF extracted entities: {len(entities)} entities")
    else:
        print("ℹ️ Post-processor not available. Using only CRF extracted entities.")

    # ================================================================
    # STEP 4.6 — EXTRACT FREQUENCIES AND DURATIONS FROM TEXT (for ALL inputs)
    # ================================================================

    if POST_PROCESSOR_AVAILABLE and extract_frequencies_from_text is not None:
        try:
            # Extract frequencies
            extracted_freqs = extract_frequencies_from_text(source_text)
            for freq in extracted_freqs:
                if freq and len(freq) > 1:
                    # Skip incomplete frequencies
                    if freq.lower() in ['twice', 'once', 'three', 'every']:
                        continue
                    # Check if this frequency already exists
                    existing = False
                    for entity in entities:
                        if entity.label == "FREQUENCY" and entity.text.lower() == freq.lower():
                            existing = True
                            break
                    if not existing:
                        entities.append(make_entity(freq, "FREQUENCY"))
                        print(f"   ➕ Added frequency: {freq}")
            
            # Extract durations
            extracted_durations = extract_durations_from_text(source_text)
            for dur in extracted_durations:
                if dur and len(dur) > 1:
                    existing = False
                    for entity in entities:
                        if entity.label == "DURATION" and entity.text.lower() == dur.lower():
                            existing = True
                            break
                    if not existing:
                        entities.append(make_entity(dur, "DURATION"))
                        print(f"   ➕ Added duration: {dur}")
                    
        except ImportError as e:
            print(f"⚠️ Could not import extraction functions: {e}")
        except Exception as e:
            print(f"⚠️ Frequency/duration extraction failed: {e}")

    # ================================================================
    # STEP 4.7 — CLEAN EXTRACTED ENTITIES (Remove remaining garbage)
    # ================================================================

    if POST_PROCESSOR_AVAILABLE and clean_post_processor_entities is not None:
        entities = clean_post_processor_entities(entities)
        print(f"🧹 After final cleaning: {len(entities)} entities")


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

    summary = (
        summarize(
            source_text,
            entities
        )
    )


    # ================================================================
    # STEP 7 — METRICS
    # ================================================================

    model_metrics = get_model_metrics(
        model_information,
        model_name,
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
# COMMAND-LINE TEST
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