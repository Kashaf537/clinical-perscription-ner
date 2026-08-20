"""
Clinical NER Baseline Evaluation
================================

Evaluates the available NER models:

    1. Rule-Based NER
    2. CRF
    3. Random Forest
    4. BioBERT

Evaluation metrics
------------------
- Precision
- Recall
- Micro-F1
- Macro-F1
- Per-entity Precision
- Per-entity Recall
- Per-entity F1
- TP / FP / FN
- Inference latency

Evaluation method
-----------------
Entity-level exact matching.

IMPORTANT
---------
This module does NOT train any model.

It evaluates already trained/saved models.

Expected model locations:

    models/crf_model.pkl
    models/random_forest_model.pkl
    models/biobert_model/

The evaluation results are returned directly as a Python dictionary.

No evaluation_results.json file is required.

Model selection
---------------
Default primary metric:

    Micro-F1

Tie-breaking order:

    1. Primary metric
    2. Macro-F1
    3. Precision
    4. Recall
    5. Lower latency
"""

import sys
import time
import importlib.util

from pathlib import Path
from collections import defaultdict

# In 16_compare_baselines.py, update the import section:

# =====================================================================
# IMPORT RUNTIME NER IMPLEMENTATIONS
# =====================================================================

from src.ner_rule_based import RuleBasedNER

# Try multiple import locations for CRF
try:
    from crf_ner import ClinicalCRFNER
except ImportError:
    try:
        from crf_ner import ClinicalCRFNER
    except ImportError:
        try:
            from src.crf_ner import ClinicalCRFNER
        except ImportError:
            # Create a dummy class if not found
            class ClinicalCRFNER:
                def __init__(self, *args, **kwargs):
                    pass
                def load_model(self, *args, **kwargs):
                    pass
                def predict(self, text):
                    return {}
            print("Warning: ClinicalCRFNER not found. Using dummy.")
            
# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# MODEL PATHS
# =====================================================================

CRF_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "crf_model.pkl"
)

RF_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_model.pkl"
)

BIOBERT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "biobert_model"
)


# =====================================================================
# ENTITY TYPES
# =====================================================================

ENTITY_TYPES = [
    "MEDICATION",
    "DOSAGE",
    "FREQUENCY",
    "DURATION",
    "SYMPTOM",
]


# =====================================================================
# TEST DATA
# =====================================================================
#
# IMPORTANT:
#
# This small set is only a smoke-test / baseline demonstration.
#
# For the actual research paper, use a proper held-out test dataset
# that was NOT used during training.
#
# =====================================================================

TEST_CASES = [

    {
        "text": (
            "Patient was prescribed Metformin "
            "500mg twice daily for diabetes"
        ),

        "expected": {
            "MEDICATION": ["Metformin"],
            "DOSAGE": ["500mg"],
            "FREQUENCY": ["twice daily"],
        },
    },

    {
        "text": (
            "Start Amoxicillin 250 mg TID "
            "for 7 days for pneumonia"
        ),

        "expected": {
            "MEDICATION": ["Amoxicillin"],
            "DOSAGE": ["250 mg"],
            "FREQUENCY": ["TID"],
            "DURATION": ["for 7 days"],
            "SYMPTOM": ["pneumonia"],
        },
    },

    {
        "text": (
            "Coreg 12.5 mg p.o. b.i.d., "
            "Lipitor 10 mg p.o. at bedtime"
        ),

        "expected": {
            "MEDICATION": ["Coreg", "Lipitor"],
            "DOSAGE": ["12.5 mg", "10 mg"],
            "FREQUENCY": [
                "b.i.d.",
                "at bedtime",
            ],
        },
    },
]


# =====================================================================
# IMPORT RUNTIME NER IMPLEMENTATIONS
# =====================================================================
#
# IMPORTANT:
#
# These are the runtime/inference classes.
#
# Do NOT import ClinicalCRFNER from:
#
#     scripts/10_train_crf_model.py
#
# because the CRF runtime implementation already exists in:
#
#     src/crf_ner.py
#
# =====================================================================

from src.ner_rule_based import RuleBasedNER
from crf_ner import ClinicalCRFNER


# =====================================================================
# NORMALIZE ENTITY TEXT
# =====================================================================

def normalize_entity_text(text):
    """
    Normalize entity text before comparison.

    Removes:

        - leading whitespace
        - trailing whitespace
        - repeated whitespace

    Matching remains exact otherwise.
    """

    if text is None:
        return ""

    text = str(text)

    text = " ".join(
        text.strip().split()
    )

    return text


# =====================================================================
# NORMALIZE ENTITY LABEL
# =====================================================================

def normalize_entity_label(label):
    """
    Normalize entity labels.

    Handles labels such as:

        MEDICATION
        B-MEDICATION
        I-MEDICATION

    The B-/I- prefix is removed because this evaluator works with
    entity-level spans rather than token-level BIO tags.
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
# NORMALIZE PREDICTIONS
# =====================================================================

def normalize_predictions(entities):
    """
    Convert model output into a standard dictionary format.

    Standard format:

        {
            "MEDICATION": ["Metformin"],
            "DOSAGE": ["500mg"],
            "FREQUENCY": ["twice daily"]
        }

    Supported output formats:

        1. Dictionary
        2. List/tuple of dictionaries
        3. Entity objects with label/text
        4. Entity objects with entity/word
        5. HuggingFace-style entities
    """

    normalized = defaultdict(list)

    # ===============================================================
    # NONE
    # ===============================================================

    if entities is None:
        return {}

    # ===============================================================
    # DICTIONARY OUTPUT
    # ===============================================================

    if isinstance(entities, dict):

        for label, values in entities.items():

            if values is None:
                continue

            if not isinstance(
                values,
                (list, tuple),
            ):
                values = [values]

            normalized_label = normalize_entity_label(
                label
            )

            if normalized_label not in ENTITY_TYPES:
                continue

            for value in values:

                # ---------------------------------------------------
                # Dictionary entity nested inside dictionary
                # ---------------------------------------------------

                if isinstance(value, dict):

                    value = value.get(
                        "text",
                        value.get(
                            "word",
                            ""
                        ),
                    )

                value = normalize_entity_text(
                    value
                )

                if value:

                    normalized[
                        normalized_label
                    ].append(value)

        return dict(normalized)

    # ===============================================================
    # LIST / TUPLE OUTPUT
    # ===============================================================

    if isinstance(
        entities,
        (list, tuple),
    ):

        for entity in entities:

            label = None
            value = None

            # -------------------------------------------------------
            # Entity object
            # -------------------------------------------------------

            if (
                hasattr(entity, "label")
                and hasattr(entity, "text")
            ):

                label = entity.label
                value = entity.text

            # -------------------------------------------------------
            # Dictionary entity
            # -------------------------------------------------------

            elif isinstance(entity, dict):

                label = entity.get(
                    "label",
                    entity.get(
                        "entity",
                        entity.get(
                            "entity_group"
                        ),
                    ),
                )

                value = entity.get(
                    "text",
                    entity.get(
                        "word"
                    ),
                )

            # -------------------------------------------------------
            # Generic object
            # -------------------------------------------------------

            else:

                if hasattr(entity, "entity"):
                    label = entity.entity

                if hasattr(entity, "word"):
                    value = entity.word

                if hasattr(entity, "text"):
                    value = entity.text

            if (
                label is None
                or value is None
            ):
                continue

            normalized_label = normalize_entity_label(
                label
            )

            if normalized_label not in ENTITY_TYPES:
                continue

            value = normalize_entity_text(
                value
            )

            if value:

                normalized[
                    normalized_label
                ].append(value)

        return dict(normalized)

    return {}


# =====================================================================
# LOAD BIOBERT CLASS
# =====================================================================

def load_biobert_class():
    """
    Dynamically load BioBERTNER from:

        scripts/14_biobert_inference.py
    """

    biobert_script = (
        PROJECT_ROOT
        / "scripts"
        / "14_biobert_inference.py"
    )

    if not biobert_script.exists():

        raise FileNotFoundError(
            "\nBioBERT inference script not found:\n"
            f"{biobert_script}"
        )

    spec = importlib.util.spec_from_file_location(
        "biobert_inference",
        biobert_script,
    )

    if spec is None or spec.loader is None:

        raise ImportError(
            "Could not create import specification "
            "for BioBERT inference script."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    if not hasattr(
        module,
        "BioBERTNER",
    ):

        raise ImportError(
            "\nBioBERTNER class was not found in:\n"
            f"{biobert_script}"
        )

    return module.BioBERTNER


# =====================================================================
# LOAD RANDOM FOREST CLASS
# =====================================================================

def load_random_forest_class():
    """
    Load RandomForestNER.

    Preferred location:

        src/random_forest_ner.py

    If that runtime module does not exist, fall back to the existing
    training script for backwards compatibility.

    This allows the project to continue working while the Random Forest
    implementation is being moved out of the training script.
    """

    # ---------------------------------------------------------------
    # Preferred runtime implementation
    # ---------------------------------------------------------------

    possible_modules = [
        (
            "src.random_forest_ner",
            "RandomForestNER",
        ),
        (
            "src.rf_ner",
            "RandomForestNER",
        ),
    ]

    for module_name, class_name in possible_modules:

        try:

            module = __import__(
                module_name,
                fromlist=[class_name],
            )

            if hasattr(
                module,
                class_name,
            ):

                return getattr(
                    module,
                    class_name,
                )

        except Exception:
            continue

    # ---------------------------------------------------------------
    # Backwards-compatible fallback
    # ---------------------------------------------------------------

    rf_script = (
        PROJECT_ROOT
        / "scripts"
        / "15_train_random_forest.py"
    )

    if not rf_script.exists():

        raise FileNotFoundError(
            "\nRandom Forest runtime implementation "
            "was not found.\n\n"
            "Expected one of:\n"
            "  src/random_forest_ner.py\n"
            "  src/rf_ner.py\n\n"
            "Fallback training script also not found:\n"
            f"{rf_script}"
        )

    spec = importlib.util.spec_from_file_location(
        "random_forest_module",
        rf_script,
    )

    if spec is None or spec.loader is None:

        raise ImportError(
            "Could not create import specification "
            "for Random Forest."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    if not hasattr(
        module,
        "RandomForestNER",
    ):

        raise ImportError(
            "\nRandomForestNER class was not found in:\n"
            f"{rf_script}"
        )

    return module.RandomForestNER


# =====================================================================
# LOAD CRF
# =====================================================================

def load_crf():

    print(
        "\nLoading CRF model..."
    )

    if not CRF_MODEL_PATH.exists():

        print(
            "\nWARNING: CRF model not found:"
        )

        print(
            CRF_MODEL_PATH
        )

        return None

    try:

        crf = ClinicalCRFNER(
            model_path=str(
                CRF_MODEL_PATH
            )
        )

        crf.load_model()

        print(
            "✓ CRF model loaded"
        )

        return crf

    except Exception as e:

        print(
            "\nWARNING: Could not load CRF:"
        )

        print(
            repr(e)
        )

        return None


# =====================================================================
# LOAD RANDOM FOREST
# =====================================================================

def load_random_forest():

    print(
        "\nLoading Random Forest model..."
    )

    if not RF_MODEL_PATH.exists():

        print(
            "\nWARNING: Random Forest model not found:"
        )

        print(
            RF_MODEL_PATH
        )

        return None

    try:

        RandomForestNER = (
            load_random_forest_class()
        )

        rf = RandomForestNER(
            model_path=str(
                RF_MODEL_PATH
            )
        )

        rf.load_model()

        print(
            "✓ Random Forest model loaded"
        )

        return rf

    except Exception as e:

        print(
            "\nWARNING: Could not load Random Forest:"
        )

        print(
            repr(e)
        )

        return None


# =====================================================================
# LOAD BIOBERT
# =====================================================================

def load_biobert():

    print(
        "\nLoading trained BioBERT model..."
    )

    if not BIOBERT_MODEL_PATH.exists():

        print(
            "\nWARNING: BioBERT model directory not found:"
        )

        print(
            BIOBERT_MODEL_PATH
        )

        return None

    try:

        BioBERTNER = (
            load_biobert_class()
        )

        biobert = BioBERTNER(
            model_path=str(
                BIOBERT_MODEL_PATH
            ),
            max_length=256,
        )

        biobert.load_model()

        print(
            "✓ BioBERT model loaded"
        )

        return biobert

    except Exception as e:

        print(
            "\nWARNING: Could not load BioBERT:"
        )

        print(
            repr(e)
        )

        return None


# =====================================================================
# LOAD ALL MODELS
# =====================================================================

def load_models():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING TRAINED NER MODELS"
    )

    print(
        "=" * 70
    )

    models = {}

    # ===============================================================
    # RULE-BASED
    # ===============================================================

    print(
        "\nLoading Rule-Based NER..."
    )

    try:

        rule_model = RuleBasedNER()

        models[
            "Rule-Based"
        ] = rule_model

        print(
            "✓ Rule-Based model loaded"
        )

    except Exception as e:

        print(
            "\nWARNING: Could not load Rule-Based NER:"
        )

        print(
            repr(e)
        )

    # ===============================================================
    # CRF
    # ===============================================================

    crf = load_crf()

    if crf is not None:

        models[
            "CRF"
        ] = crf

    # ===============================================================
    # RANDOM FOREST
    # ===============================================================

    rf = load_random_forest()

    if rf is not None:

        models[
            "Random Forest"
        ] = rf

    # ===============================================================
    # BIOBERT
    # ===============================================================

    biobert = load_biobert()

    if biobert is not None:

        models[
            "BioBERT"
        ] = biobert

    return models


# =====================================================================
# MODEL PREDICTION
# =====================================================================

def predict_with_model(
    model,
    text,
):
    """
    Run prediction using a supported NER model.

    Supported interfaces:

        Rule-Based:
            extract_entities(text)

        ML:
            predict(text)

    The output is normalized into the standard dictionary format.
    """

    # ===============================================================
    # RULE-BASED
    # ===============================================================

    if hasattr(
        model,
        "extract_entities",
    ):

        entities = model.extract_entities(
            text
        )

        return normalize_predictions(
            entities
        )

    # ===============================================================
    # ML MODELS
    # ===============================================================

    if hasattr(
        model,
        "predict",
    ):

        entities = model.predict(
            text
        )

        return normalize_predictions(
            entities
        )

    raise AttributeError(
        f"Model {type(model).__name__} does not provide "
        "either predict() or extract_entities()."
    )


# =====================================================================
# EXACT ENTITY MATCHING
# =====================================================================

def calculate_entity_counts(
    expected,
    predicted,
):
    """
    Calculate TP, FP and FN using entity-level exact matching.

    Duplicate entities are handled correctly.
    """

    counts = {}

    for entity_type in ENTITY_TYPES:

        expected_entities = [
            normalize_entity_text(x)
            for x in expected.get(
                entity_type,
                [],
            )
        ]

        predicted_entities = [
            normalize_entity_text(x)
            for x in predicted.get(
                entity_type,
                [],
            )
        ]

        expected_remaining = list(
            expected_entities
        )

        predicted_remaining = list(
            predicted_entities
        )

        tp = 0

        for entity in list(
            predicted_remaining
        ):

            if entity in expected_remaining:

                tp += 1

                predicted_remaining.remove(
                    entity
                )

                expected_remaining.remove(
                    entity
                )

        fp = len(
            predicted_remaining
        )

        fn = len(
            expected_remaining
        )

        counts[
            entity_type
        ] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
        }

    return counts


# =====================================================================
# METRIC CALCULATION
# =====================================================================

def calculate_metrics(
    entity_counts,
):
    """
    Calculate:

        Precision
        Recall
        Micro-F1
        Macro-F1
        Per-entity metrics
    """

    per_entity = {}

    total_tp = 0
    total_fp = 0
    total_fn = 0

    f1_values = []

    for entity_type in ENTITY_TYPES:

        tp = entity_counts[
            entity_type
        ][
            "TP"
        ]

        fp = entity_counts[
            entity_type
        ][
            "FP"
        ]

        fn = entity_counts[
            entity_type
        ][
            "FN"
        ]

        # -----------------------------------------------------------
        # Precision
        # -----------------------------------------------------------

        if tp + fp > 0:

            precision = (
                tp
                /
                (tp + fp)
            )

        else:

            precision = 0.0

        # -----------------------------------------------------------
        # Recall
        # -----------------------------------------------------------

        if tp + fn > 0:

            recall = (
                tp
                /
                (tp + fn)
            )

        else:

            recall = 0.0

        # -----------------------------------------------------------
        # F1
        # -----------------------------------------------------------

        if precision + recall > 0:

            f1 = (
                2
                * precision
                * recall
                /
                (
                    precision
                    +
                    recall
                )
            )

        else:

            f1 = 0.0

        per_entity[
            entity_type
        ] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "TP": tp,
            "FP": fp,
            "FN": fn,
        }

        total_tp += tp
        total_fp += fp
        total_fn += fn

        f1_values.append(
            f1
        )

    # ===============================================================
    # MICRO PRECISION
    # ===============================================================

    if total_tp + total_fp > 0:

        micro_precision = (
            total_tp
            /
            (
                total_tp
                +
                total_fp
            )
        )

    else:

        micro_precision = 0.0

    # ===============================================================
    # MICRO RECALL
    # ===============================================================

    if total_tp + total_fn > 0:

        micro_recall = (
            total_tp
            /
            (
                total_tp
                +
                total_fn
            )
        )

    else:

        micro_recall = 0.0

    # ===============================================================
    # MICRO F1
    # ===============================================================

    if (
        micro_precision
        +
        micro_recall
        >
        0
    ):

        micro_f1 = (
            2
            * micro_precision
            * micro_recall
            /
            (
                micro_precision
                +
                micro_recall
            )
        )

    else:

        micro_f1 = 0.0

    # ===============================================================
    # MACRO F1
    # ===============================================================

    if f1_values:

        macro_f1 = (
            sum(f1_values)
            /
            len(f1_values)
        )

    else:

        macro_f1 = 0.0

    return {
        "precision": micro_precision,
        "recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "per_entity": per_entity,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
    }


# =====================================================================
# EVALUATE ONE MODEL
# =====================================================================

def evaluate_model(
    model_name,
    model,
    verbose=True,
):
    """
    Evaluate one model over all TEST_CASES.
    """

    if verbose:

        print(
            "\n" + "=" * 70
        )

        print(
            f"EVALUATING: {model_name}"
        )

        print(
            "=" * 70
        )

    entity_counts = {

        entity_type: {
            "TP": 0,
            "FP": 0,
            "FN": 0,
        }

        for entity_type in ENTITY_TYPES
    }

    inference_times = []

    successful_tests = 0

    # ===============================================================
    # TEST EACH DOCUMENT
    # ===============================================================

    for test_number, test in enumerate(
        TEST_CASES,
        start=1,
    ):

        text = test[
            "text"
        ]

        expected = test[
            "expected"
        ]

        if verbose:

            print(
                f"\nTest {test_number}:"
            )

            print(
                f"Text: {text}"
            )

        # -----------------------------------------------------------
        # Prediction
        # -----------------------------------------------------------

        start_time = time.perf_counter()

        try:

            predicted = predict_with_model(
                model,
                text,
            )

        except Exception as e:

            if verbose:

                print(
                    "\nWARNING: Prediction failed "
                    f"for test document {test_number}"
                )

                print(
                    f"Error: {repr(e)}"
                )

            continue

        end_time = time.perf_counter()

        inference_time = (
            end_time
            -
            start_time
        )

        inference_times.append(
            inference_time
        )

        successful_tests += 1

        # -----------------------------------------------------------
        # Calculate counts
        # -----------------------------------------------------------

        counts = calculate_entity_counts(
            expected,
            predicted,
        )

        for entity_type in ENTITY_TYPES:

            entity_counts[
                entity_type
            ][
                "TP"
            ] += counts[
                entity_type
            ][
                "TP"
            ]

            entity_counts[
                entity_type
            ][
                "FP"
            ] += counts[
                entity_type
            ][
                "FP"
            ]

            entity_counts[
                entity_type
            ][
                "FN"
            ] += counts[
                entity_type
            ][
                "FN"
            ]

        if verbose:

            print(
                f"Prediction: {predicted}"
            )

            print(
                "Inference time: "
                f"{inference_time:.4f} seconds"
            )

    # ===============================================================
    # NO SUCCESSFUL TESTS
    # ===============================================================

    if successful_tests == 0:

        return None

    # ===============================================================
    # METRICS
    # ===============================================================

    metrics = calculate_metrics(
        entity_counts
    )

    # ===============================================================
    # LATENCY
    # ===============================================================

    metrics[
        "latency"
    ] = (
        sum(inference_times)
        /
        len(inference_times)
    )

    metrics[
        "successful_tests"
    ] = successful_tests

    metrics[
        "total_tests"
    ] = len(TEST_CASES)

    return metrics


# =====================================================================
# AUTOMATIC MODEL SELECTION
# =====================================================================

def select_best_model(
    results,
    primary_metric="micro_f1",
):
    """
    Automatically select the best model.

    Ranking priority:

        1. Primary metric
        2. Macro-F1
        3. Precision
        4. Recall
        5. Lower latency
    """

    if not results:
        return None

    valid_metrics = {
        "precision",
        "recall",
        "micro_f1",
        "macro_f1",
    }

    if primary_metric not in valid_metrics:

        raise ValueError(
            f"Invalid primary metric: {primary_metric}. "
            f"Choose from: {sorted(valid_metrics)}"
        )

    def ranking_key(item):

        model_name, metrics = item

        return (
            metrics.get(
                primary_metric,
                0.0,
            ),

            metrics.get(
                "macro_f1",
                0.0,
            ),

            metrics.get(
                "precision",
                0.0,
            ),

            metrics.get(
                "recall",
                0.0,
            ),

            -metrics.get(
                "latency",
                float("inf"),
            ),
        )

    ranking = sorted(
        results.items(),
        key=ranking_key,
        reverse=True,
    )

    best_model_name = ranking[0][0]

    return {
        "model_name": best_model_name,
        "metrics": results[
            best_model_name
        ],
        "ranking": ranking,
        "primary_metric": primary_metric,
    }


# =====================================================================
# EVALUATE ALL MODELS
# =====================================================================

def evaluate_all_models(
    verbose=True,
    selection_metric="micro_f1",
):
    """
    Main reusable evaluation function.

    Example:

        results = evaluate_all_models()

    No JSON file is required.
    """

    if verbose:

        print(
            "\n" + "=" * 70
        )

        print(
            "CLINICAL NER BASELINE EVALUATION"
        )

        print(
            "=" * 70
        )

        print(
            "\nEvaluation metrics:"
        )

        print(
            "  • Precision"
        )

        print(
            "  • Recall"
        )

        print(
            "  • Micro-F1"
        )

        print(
            "  • Macro-F1"
        )

        print(
            "  • Per-entity F1"
        )

        print(
            "  • TP / FP / FN"
        )

        print(
            "  • Inference latency"
        )

        print(
            "\nEvaluation method:"
        )

        print(
            "  Entity-level exact matching"
        )

        print(
            "\nProject root:"
        )

        print(
            PROJECT_ROOT
        )

    # ===============================================================
    # LOAD MODELS
    # ===============================================================

    models = load_models()

    if not models:

        raise RuntimeError(
            "No NER models could be loaded."
        )

    if verbose:

        print(
            "\n" + "=" * 70
        )

        print(
            "MODELS AVAILABLE FOR EVALUATION"
        )

        print(
            "=" * 70
        )

        for model_name in models:

            print(
                f"  ✓ {model_name}"
            )

    # ===============================================================
    # EVALUATE
    # ===============================================================

    results = {}

    for model_name, model in models.items():

        metrics = evaluate_model(
            model_name,
            model,
            verbose=verbose,
        )

        if metrics is not None:

            results[
                model_name
            ] = metrics

    if not results:

        raise RuntimeError(
            "No models produced valid evaluation results."
        )

    # ===============================================================
    # AUTOMATIC SELECTION
    # ===============================================================

    selection = select_best_model(
        results,
        primary_metric=selection_metric,
    )

    # ===============================================================
    # DISPLAY
    # ===============================================================

    if verbose:

        print_results(
            results
        )

        print_speed_ranking(
            results
        )

        print_selection_result(
            selection
        )

    return results


# =====================================================================
# PRINT RESULTS
# =====================================================================

def print_results(
    results,
):
    """
    Print final evaluation tables.
    """

    print(
        "\n" + "=" * 100
    )

    print(
        "NER EVALUATION RESULTS"
    )

    print(
        "=" * 100
    )

    # ===============================================================
    # OVERALL METRICS
    # ===============================================================

    print(
        "\nOverall Metrics:"
    )

    print(
        "-" * 100
    )

    print(
        f"{'Model':<20}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'Micro-F1':>12}"
        f"{'Macro-F1':>12}"
        f"{'Latency(s)':>14}"
    )

    print(
        "-" * 100
    )

    for model_name, metrics in results.items():

        print(
            f"{model_name:<20}"
            f"{metrics['precision']:>12.3f}"
            f"{metrics['recall']:>12.3f}"
            f"{metrics['micro_f1']:>12.3f}"
            f"{metrics['macro_f1']:>12.3f}"
            f"{metrics['latency']:>14.4f}"
        )

    # ===============================================================
    # PER ENTITY F1
    # ===============================================================

    print(
        "\n\nPer-Entity F1:"
    )

    print(
        "-" * 100
    )

    print(
        f"{'Model':<20}"
        f"{'Medication':>14}"
        f"{'Dosage':>12}"
        f"{'Frequency':>14}"
        f"{'Duration':>12}"
        f"{'Symptom':>12}"
    )

    print(
        "-" * 100
    )

    for model_name, metrics in results.items():

        per_entity = metrics[
            "per_entity"
        ]

        print(
            f"{model_name:<20}"
            f"{per_entity['MEDICATION']['f1']:>14.3f}"
            f"{per_entity['DOSAGE']['f1']:>12.3f}"
            f"{per_entity['FREQUENCY']['f1']:>14.3f}"
            f"{per_entity['DURATION']['f1']:>12.3f}"
            f"{per_entity['SYMPTOM']['f1']:>12.3f}"
        )

    # ===============================================================
    # DETAILED METRICS
    # ===============================================================

    print(
        "\n\nDetailed Per-Entity Metrics:"
    )

    print(
        "-" * 100
    )

    for model_name, metrics in results.items():

        print(
            f"\n{model_name}:"
        )

        for entity_type in ENTITY_TYPES:

            data = metrics[
                "per_entity"
            ][
                entity_type
            ]

            print(
                f"  {entity_type:<12}"
                f" Precision={data['precision']:.3f}"
                f"  Recall={data['recall']:.3f}"
                f" F1={data['f1']:.3f}"
                f"  (TP={data['TP']},"
                f" FP={data['FP']},"
                f" FN={data['FN']})"
            )


# =====================================================================
# SPEED RANKING
# =====================================================================

def print_speed_ranking(
    results,
):
    """
    Display models ranked by inference latency.
    """

    if not results:
        return

    print(
        "\n" + "=" * 100
    )

    print(
        "INFERENCE SPEED RANKING"
    )

    print(
        "=" * 100
    )

    print(
        "-" * 60
    )

    ranking = sorted(
        results.items(),
        key=lambda item:
            item[1]["latency"],
    )

    for rank, (
        model_name,
        metrics,
    ) in enumerate(
        ranking,
        start=1,
    ):

        print(
            f"{rank}. "
            f"{model_name:<20}"
            f"{metrics['latency']:.4f}s"
        )


# =====================================================================
# PRINT AUTOMATIC MODEL SELECTION
# =====================================================================

def print_selection_result(
    selection,
):
    """
    Display automatically selected model.
    """

    if not selection:
        return

    print(
        "\n" + "=" * 100
    )

    print(
        "AUTOMATIC MODEL SELECTION"
    )

    print(
        "=" * 100
    )

    print(
        f"\nSelection metric: "
        f"{selection['primary_metric']}"
    )

    print(
        "\nBEST MODEL:"
    )

    print(
        f"  ✓ {selection['model_name']}"
    )

    metrics = selection[
        "metrics"
    ]

    print(
        f"\n  Precision : "
        f"{metrics['precision']:.3f}"
    )

    print(
        f"  Recall    : "
        f"{metrics['recall']:.3f}"
    )

    print(
        f"  Micro-F1  : "
        f"{metrics['micro_f1']:.3f}"
    )

    print(
        f"  Macro-F1  : "
        f"{metrics['macro_f1']:.3f}"
    )

    print(
        f"  Latency   : "
        f"{metrics['latency']:.4f}s"
    )

    print(
        "\nModel ranking:"
    )

    for rank, (
        model_name,
        metrics,
    ) in enumerate(
        selection["ranking"],
        start=1,
    ):

        print(
            f"  {rank}. "
            f"{model_name:<20}"
            f"Micro-F1={metrics['micro_f1']:.3f} "
            f"Macro-F1={metrics['macro_f1']:.3f}"
        )


# =====================================================================
# CONVENIENCE FUNCTION
# =====================================================================

def get_best_model(
    selection_metric="micro_f1",
    verbose=True,
):
    """
    Convenience function for the application.

    Loads, evaluates and selects the best available model.

    Returns:

        {
            "model_name": "...",
            "model": model_object,
            "metrics": {...},
            "all_results": {...},
            "ranking": [...]
        }
    """

    results = evaluate_all_models(
        verbose=verbose,
        selection_metric=selection_metric,
    )

    selection = select_best_model(
        results,
        primary_metric=selection_metric,
    )

    if selection is None:

        raise RuntimeError(
            "Could not automatically select a model."
        )

    selected_model_name = selection[
        "model_name"
    ]

    # ---------------------------------------------------------------
    # Load models again to obtain actual model object.
    # ---------------------------------------------------------------

    models = load_models()

    selected_model = models.get(
        selected_model_name
    )

    if selected_model is None:

        raise RuntimeError(
            "The selected model could not be loaded: "
            f"{selected_model_name}"
        )

    return {
        "model_name": selected_model_name,

        "model": selected_model,

        "metrics": selection[
            "metrics"
        ],

        "all_results": results,

        "ranking": selection[
            "ranking"
        ],

        "selection_metric": selection[
            "primary_metric"
        ],
    }


# =====================================================================
# MAIN
# =====================================================================

def test_models():
    """
    Backwards-compatible entry point.

    Running:

        python scripts/16_compare_baselines.py

    evaluates all available models and automatically selects the
    best model.
    """

    try:

        results = evaluate_all_models(
            verbose=True,
            selection_metric="micro_f1",
        )

        print(
            "\n" + "=" * 70
        )

        print(
            "BASELINE EVALUATION COMPLETE"
        )

        print(
            "=" * 70
        )

        print(
            "\nEvaluation results are available directly "
            "in memory."
        )

        print(
            "\nNo evaluation_results.json file is required."
        )

        return results

    except Exception as e:

        print(
            "\nERROR DURING BASELINE EVALUATION:"
        )

        print(
            repr(e)
        )

        return None


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    test_models()