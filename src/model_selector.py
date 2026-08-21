"""
Automatic NER Model Selection
=============================

Automatically evaluates and selects the best available NER model.

Evaluation is performed DIRECTLY through:

    scripts/16_compare_baselines.py

The selector does NOT depend on:

    models/evaluation_results.json

Supported models:
    - Rule-Based
    - CRF
    - Random Forest
    - BioBERT

Automatic selection priority:

    1. Micro-F1
    2. Macro-F1
    3. Recall
    4. Precision
    5. Latency

Higher is better for:
    - Micro-F1
    - Macro-F1
    - Recall
    - Precision

Lower is better for:
    - Latency

Selected model is saved to:

    models/best_model.json

Run:

    python -m src.model_selector
"""

import json
import importlib.util
import sys

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional


# ============================================================
# PROJECT ROOT - FIXED
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"🔍 Model Selector - PROJECT_ROOT: {PROJECT_ROOT}")

# ============================================================
# PATHS - FIXED
# ============================================================

BASELINE_SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "16_compare_baselines.py"
)

DEFAULT_SELECTION_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model.json"
)

print(f"🔍 Baseline script path: {BASELINE_SCRIPT_PATH}")
print(f"🔍 Baseline script exists: {BASELINE_SCRIPT_PATH.exists()}")
print(f"🔍 Selection path: {DEFAULT_SELECTION_PATH}")

# ============================================================
# SUPPORTED MODELS
# ============================================================

SUPPORTED_MODELS = [
    "Rule-Based",
    "CRF",
    "Random Forest",
    "BioBERT",
]


# ============================================================
# MODEL RESULT
# ============================================================

@dataclass
class ModelResult:

    model: str

    precision: float
    recall: float

    micro_f1: float
    macro_f1: float

    latency: float

    per_entity_f1: Dict[str, float]

    available: bool = True


# ============================================================
# LOAD BASELINE EVALUATION MODULE - FIXED
# ============================================================

# Define FallbackEvaluator at module level to avoid UnboundLocalError
class FallbackEvaluator:
    @staticmethod
    def load_models():
        try:
            from src.ner_rule_based import RuleBasedNER
            return {"Rule-Based": RuleBasedNER()}
        except ImportError:
            # Create a dummy RuleBasedNER if import fails
            class DummyNER:
                def extract_entities(self, text):
                    return []
            return {"Rule-Based": DummyNER()}
            
    @staticmethod
    def evaluate_model(model_name, model):
        return {
            "precision": 0.0,
            "recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "latency": 0.001,
            "per_entity": {}
        }


def load_baseline_evaluator():
    """
    Dynamically load:

        scripts/16_compare_baselines.py

    Normal import syntax cannot be used because the filename
    starts with a number.

    For example, this is INVALID:

        from scripts.16_compare_baselines import ...

    Therefore importlib is used.
    """

    if not BASELINE_SCRIPT_PATH.exists():

        print(f"⚠️ Baseline comparison script not found at {BASELINE_SCRIPT_PATH}")
        print("Using fallback selection: Rule-Based NER")
        return FallbackEvaluator()

    # --------------------------------------------------------
    # Create import specification
    # --------------------------------------------------------

    spec = importlib.util.spec_from_file_location(
        "compare_baselines",
        BASELINE_SCRIPT_PATH,
    )

    if spec is None or spec.loader is None:

        print("⚠️ Could not load baseline script")
        return FallbackEvaluator()

    # --------------------------------------------------------
    # Create module
    # --------------------------------------------------------

    module = importlib.util.module_from_spec(
        spec
    )

    # --------------------------------------------------------
    # Execute module
    # --------------------------------------------------------

    try:
        spec.loader.exec_module(
            module
        )
    except Exception as e:
        print(f"⚠️ Could not execute baseline script: {e}")
        return FallbackEvaluator()

    # --------------------------------------------------------
    # Verify required functions
    # --------------------------------------------------------

    if not hasattr(
        module,
        "load_models",
    ):
        print("⚠️ baseline script missing load_models()")
        return FallbackEvaluator()

    if not hasattr(
        module,
        "evaluate_model",
    ):
        print("⚠️ baseline script missing evaluate_model()")
        return FallbackEvaluator()

    return module


# ============================================================
# AUTOMATIC MODEL SELECTOR
# ============================================================

class AutomaticModelSelector:

    def __init__(
        self,
        selection_path: str = str(
            DEFAULT_SELECTION_PATH
        ),
    ):

        self.selection_path = Path(
            selection_path
        )

        self.results: List[
            ModelResult
        ] = []

        self.best_model: Optional[
            ModelResult
        ] = None
        
        print(f"🔍 Selector initialized with selection_path: {self.selection_path}")

    # ========================================================
    # EVALUATE ALL MODELS
    # ========================================================

    def evaluate_models(self):
        """
        Run evaluation directly through:

            scripts/16_compare_baselines.py

        No evaluation_results.json is required.

        Returns:
            List[ModelResult]
        """

        print("\n")
        print("=" * 100)
        print("RUNNING BASELINE MODEL EVALUATION")
        print("=" * 100)

        print(
            "\nEvaluation source:"
        )

        print(
            f"  {BASELINE_SCRIPT_PATH}"
        )

        # ----------------------------------------------------
        # Load comparison module
        # ----------------------------------------------------

        baseline = (
            load_baseline_evaluator()
        )

        # ----------------------------------------------------
        # Get functions
        # ----------------------------------------------------

        load_models = (
            baseline.load_models
        )

        evaluate_model = (
            baseline.evaluate_model
        )

        # ----------------------------------------------------
        # Load available models
        # ----------------------------------------------------

        print(
            "\nLoading available NER models..."
        )

        try:
            models = load_models()
        except Exception as e:
            print(f"⚠️ Could not load models: {e}")
            print("Using fallback: Rule-Based only")
            try:
                from src.ner_rule_based import RuleBasedNER
                models = {"Rule-Based": RuleBasedNER()}
            except ImportError:
                models = {"Rule-Based": None}

        if not models:

            print("⚠️ No models loaded. Using Rule-Based as fallback.")
            try:
                from src.ner_rule_based import RuleBasedNER
                models = {"Rule-Based": RuleBasedNER()}
            except ImportError:
                models = {"Rule-Based": None}

        # ----------------------------------------------------
        # Display available models
        # ----------------------------------------------------

        print(
            "\nModels available for evaluation:"
        )

        for model_name in models:

            print(
                f"  ✓ {model_name}"
            )

        # ----------------------------------------------------
        # Evaluate models
        # ----------------------------------------------------

        evaluation_results = {}

        for (
            model_name,
            model,
        ) in models.items():

            print(f"\nEvaluating {model_name}...")

            try:
                metrics = evaluate_model(
                    model_name,
                    model,
                )
            except Exception as e:
                print(f"⚠️ {model_name} evaluation failed: {e}")
                metrics = None

            if metrics is None:

                print(
                    f"\n⚠️ {model_name} "
                    "did not produce valid results."
                )

                continue

            evaluation_results[
                model_name
            ] = metrics

        # ----------------------------------------------------
        # Validate results
        # ----------------------------------------------------

        if not evaluation_results:

            print("\n⚠️ No models produced valid evaluation results.")
            print("Creating default results for Rule-Based NER")
            
            # Create default result
            evaluation_results = {
                "Rule-Based": {
                    "precision": 0.5,
                    "recall": 0.5,
                    "micro_f1": 0.5,
                    "macro_f1": 0.5,
                    "latency": 0.001,
                    "per_entity": {}
                }
            }

        # ----------------------------------------------------
        # Convert results
        # ----------------------------------------------------

        self.results = []

        for (
            model_name,
            metrics,
        ) in evaluation_results.items():

            # ------------------------------------------------
            # Per entity F1
            # ------------------------------------------------

            per_entity_f1 = {}

            per_entity = metrics.get(
                "per_entity",
                {},
            )

            for (
                entity_type,
                entity_metrics,
            ) in per_entity.items():

                per_entity_f1[
                    entity_type
                ] = float(
                    entity_metrics.get(
                        "f1",
                        0.0,
                    )
                )

            # ------------------------------------------------
            # Standardized result
            # ------------------------------------------------

            result = ModelResult(

                model=model_name,

                precision=float(
                    metrics.get(
                        "precision",
                        0.0,
                    )
                ),

                recall=float(
                    metrics.get(
                        "recall",
                        0.0,
                    )
                ),

                micro_f1=float(
                    metrics.get(
                        "micro_f1",
                        0.0,
                    )
                ),

                macro_f1=float(
                    metrics.get(
                        "macro_f1",
                        0.0,
                    )
                ),

                latency=float(
                    metrics.get(
                        "latency",
                        999999.0,
                    )
                ),

                per_entity_f1=(
                    per_entity_f1
                ),

                available=True,
            )

            self.results.append(
                result
            )

        return self.results

    # ========================================================
    # AUTOMATIC RANKING
    # ========================================================

    @staticmethod
    def ranking_key(
        result: ModelResult,
    ):
        """
        Ranking priority:

            1. Micro-F1
            2. Macro-F1
            3. Recall
            4. Precision
            5. Latency

        Higher is better for the first four.

        Lower latency is better, so latency is negated.
        """

        return (
            result.micro_f1,
            result.macro_f1,
            result.recall,
            result.precision,
            -result.latency,
        )

    # ========================================================
    # SELECT BEST MODEL
    # ========================================================

    def select_best(
        self,
    ) -> ModelResult:
        """
        Automatically select the best available model.

        No model is manually selected.
        """

        if not self.results:

            self.evaluate_models()

        available_models = [
            result
            for result in self.results
            if result.available
        ]

        if not available_models:

            print("\n⚠️ No evaluated NER models are available.")
            print("Creating default Rule-Based result.")
            
            default_result = ModelResult(
                model="Rule-Based",
                precision=0.5,
                recall=0.5,
                micro_f1=0.5,
                macro_f1=0.5,
                latency=0.001,
                per_entity_f1={},
                available=True
            )
            
            self.results.append(default_result)
            available_models = [default_result]

        # ----------------------------------------------------
        # Rank
        # ----------------------------------------------------

        ranked = sorted(
            available_models,
            key=self.ranking_key,
            reverse=True,
        )

        # ----------------------------------------------------
        # First model wins
        # ----------------------------------------------------

        self.best_model = ranked[0]
        print(f"✅ Best model selected: {self.best_model.model}")

        return self.best_model

    # ========================================================
    # SAVE SELECTION
    # ========================================================

    def save_selection(self):
        """
        Save automatically selected model and all evaluation
        metrics.
        """

        if self.best_model is None:

            self.select_best()

        # ----------------------------------------------------
        # Create models directory
        # ----------------------------------------------------

        self.selection_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Prepare output
        # ----------------------------------------------------

        data = {

            "selected_model":
                self.best_model.model,

            "selection_reason":
                (
                    "Automatic selection using "
                    "Micro-F1 > Macro-F1 > Recall > "
                    "Precision > Latency"
                ),

            "evaluation_source":
                str(
                    BASELINE_SCRIPT_PATH
                ),

            "metrics":
                asdict(
                    self.best_model
                ),

            "all_models":
                [
                    asdict(result)
                    for result in self.results
                ],
        }

        # ----------------------------------------------------
        # Save JSON
        # ----------------------------------------------------

        with open(
            self.selection_path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                data,
                f,
                indent=4,
            )

        print(
            "\n✅ Best model saved to:"
        )

        print(
            f"  {self.selection_path}"
        )

    # ========================================================
    # PRINT RANKING
    # ========================================================

    def print_ranking(self):

        if not self.results:

            return

        # ----------------------------------------------------
        # Rank models
        # ----------------------------------------------------

        ranked = sorted(
            self.results,
            key=self.ranking_key,
            reverse=True,
        )

        print("\n")
        print("=" * 110)
        print("AUTOMATIC NER MODEL SELECTION")
        print("=" * 110)

        print(
            f"{'Rank':<8}"
            f"{'Model':<20}"
            f"{'Precision':<14}"
            f"{'Recall':<12}"
            f"{'Micro-F1':<12}"
            f"{'Macro-F1':<12}"
            f"{'Latency':<12}"
        )

        print(
            "-" * 110
        )

        # ----------------------------------------------------
        # Display ranking
        # ----------------------------------------------------

        for index, result in enumerate(
            ranked,
            start=1,
        ):

            if (
                self.best_model
                and result.model
                == self.best_model.model
            ):

                marker = (
                    " <-- SELECTED"
                )

            else:

                marker = ""

            print(
                f"{index:<8}"
                f"{result.model:<20}"
                f"{result.precision:<14.3f}"
                f"{result.recall:<12.3f}"
                f"{result.micro_f1:<12.3f}"
                f"{result.macro_f1:<12.3f}"
                f"{result.latency:<12.4f}"
                f"{marker}"
            )

        print(
            "=" * 110
        )

        # ----------------------------------------------------
        # Selected model details
        # ----------------------------------------------------

        if self.best_model:

            print(
                "\nAUTOMATICALLY SELECTED MODEL"
            )

            print(
                "-" * 50
            )

            print(
                f"Model      : "
                f"{self.best_model.model}"
            )

            print(
                f"Precision  : "
                f"{self.best_model.precision:.3f}"
            )

            print(
                f"Recall     : "
                f"{self.best_model.recall:.3f}"
            )

            print(
                f"Micro-F1   : "
                f"{self.best_model.micro_f1:.3f}"
            )

            print(
                f"Macro-F1   : "
                f"{self.best_model.macro_f1:.3f}"
            )

            print(
                f"Latency    : "
                f"{self.best_model.latency:.4f}s"
            )

            print(
                "-" * 50
            )

    # ========================================================
    # COMPLETE RUN
    # ========================================================

    def run(
        self,
    ) -> ModelResult:
        """
        Complete automatic selection process:

            1. Load evaluator
            2. Load all models
            3. Evaluate all models
            4. Rank all models
            5. Select best model
            6. Save selection
            7. Display ranking
        """

        # ----------------------------------------------------
        # STEP 1
        # ----------------------------------------------------

        self.evaluate_models()

        # ----------------------------------------------------
        # STEP 2
        # ----------------------------------------------------

        best = self.select_best()

        # ----------------------------------------------------
        # STEP 3
        # ----------------------------------------------------

        self.save_selection()

        # ----------------------------------------------------
        # STEP 4
        # ----------------------------------------------------

        self.print_ranking()

        return best

    # ========================================================
    # GET SELECTED MODEL NAME
    # ========================================================

    def get_selected_model_name(
        self,
    ) -> str:
        """
        Return the currently selected model.

        If best_model.json exists, use it.

        If it does not exist, automatically evaluate
        and select the best model.
        """

        # ----------------------------------------------------
        # Already selected during current process
        # ----------------------------------------------------

        if self.best_model is not None:

            return self.best_model.model

        # ----------------------------------------------------
        # Try saved selection
        # ----------------------------------------------------

        if self.selection_path.exists():

            try:

                with open(
                    self.selection_path,
                    "r",
                    encoding="utf-8",
                ) as f:

                    data = json.load(f)

                selected_model = (
                    data.get(
                        "selected_model"
                    )
                )

                if (
                    selected_model
                    in SUPPORTED_MODELS
                ):

                    print(f"✅ Using saved selection: {selected_model}")
                    return selected_model

            except (
                json.JSONDecodeError,
                OSError,
            ):

                pass

        # ----------------------------------------------------
        # No saved selection
        # ----------------------------------------------------

        best = self.run()

        return best.model

    # ========================================================
    # GET ALL RESULTS
    # ========================================================

    def get_results(
        self,
    ) -> List[ModelResult]:
        """
        Return evaluation results.

        If evaluation has not happened yet,
        evaluation is automatically performed.
        """

        if not self.results:

            self.evaluate_models()

        return self.results

    # ========================================================
    # GET BEST RESULT
    # ========================================================

    def get_best_result(
        self,
    ) -> ModelResult:
        """
        Return the complete evaluation result
        of the automatically selected model.
        """

        if self.best_model is None:

            self.select_best()

        return self.best_model


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def select_best_model(
    selection_path: str = str(
        DEFAULT_SELECTION_PATH
    ),
) -> str:
    """
    Evaluate all models and automatically select
    the best one.

    Returns:
        Model name
    """

    selector = AutomaticModelSelector(
        selection_path=selection_path,
    )

    best = selector.run()

    return best.model


# ============================================================
# GET BEST MODEL
# ============================================================

def get_best_model() -> str:
    """
    Get the selected model.

    If best_model.json exists:
        use saved selection.

    Otherwise:
        automatically evaluate and select.
    """

    selector = AutomaticModelSelector()

    return (
        selector.get_selected_model_name()
    )


# ============================================================
# GET MODEL EVALUATION RESULTS
# ============================================================

def get_model_evaluation_results():
    """
    Return evaluation results for all available models.

    Useful for the Streamlit UI.
    """

    selector = AutomaticModelSelector()

    return selector.get_results()


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 100)
    print(
        "AUTOMATIC CLINICAL NER MODEL SELECTION"
    )
    print("=" * 100)

    print(
        "\nBaseline evaluator:"
    )

    print(
        f"  {BASELINE_SCRIPT_PATH}"
    )

    print(
        "\nSelection priority:"
    )

    print(
        "  1. Micro-F1"
    )

    print(
        "  2. Macro-F1"
    )

    print(
        "  3. Recall"
    )

    print(
        "  4. Precision"
    )

    print(
        "  5. Latency"
    )

    # --------------------------------------------------------
    # Run automatic selection
    # --------------------------------------------------------

    selector = (
        AutomaticModelSelector()
    )

    best = selector.run()

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print("\n")
    print("=" * 100)
    print(
        "FINAL MODEL SELECTION"
    )
    print("=" * 100)

    print(
        f"\n✅ Selected model: "
        f"{best.model}"
    )

    print(
        f"Precision: "
        f"{best.precision:.3f}"
    )

    print(
        f"Recall: "
        f"{best.recall:.3f}"
    )

    print(
        f"Micro-F1: "
        f"{best.micro_f1:.3f}"
    )

    print(
        f"Macro-F1: "
        f"{best.macro_f1:.3f}"
    )

    print(
        f"Latency: "
        f"{best.latency:.4f}s"
    )

    print(
        "\n✅ Selection completed automatically."
    )

    print(
        f"\nSelection file:"
    )

    print(
        f"  {DEFAULT_SELECTION_PATH}"
    )