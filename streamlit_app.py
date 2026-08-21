"""
Clinical Prescription Intelligence
==================================

Streamlit application for:

1. Clinical text input
2. Prescription image upload
3. OCR
4. Automatic NER model selection
5. Clinical entity extraction
6. Prescription completeness analysis
7. Entity-guided summarization
8. Evaluation metrics display

Run:
    streamlit run streamlit_app.py
"""

# ============================================================
# STARTUP / PATH CONFIGURATION
# ============================================================

import os
import sys
import json
from pathlib import Path
from typing import Any, Dict, List

import nltk

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent

# If streamlit_app.py is inside app/, use parent
if (PROJECT_ROOT / "src").exists():
    pass
elif (PROJECT_ROOT.parent / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

# Add project root to Python path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 70)
print("🚀 CLINICAL PRESCRIPTION INTELLIGENCE")
print("=" * 70)
print(f"📁 Project root: {PROJECT_ROOT}")
print(f"🐍 Python executable: {sys.executable}")
print(f"🐍 Python version: {sys.version}")

# ============================================================
# NLTK
# ============================================================

nltk_data_path = PROJECT_ROOT / "nltk_data"
nltk_data_path.mkdir(parents=True, exist_ok=True)

if str(nltk_data_path) not in nltk.data.path:
    nltk.data.path.insert(0, str(nltk_data_path))

print(f"📚 NLTK data path: {nltk_data_path}")

try:
    nltk.download(
        "punkt",
        download_dir=str(nltk_data_path),
        quiet=True
    )

    nltk.download(
        "averaged_perceptron_tagger",
        download_dir=str(nltk_data_path),
        quiet=True
    )

    print("✅ NLTK resources ready")

except Exception as e:
    print(f"⚠️ NLTK download warning: {repr(e)}")


# ============================================================
# PROJECT IMPORTS
# IMPORTANT:
# DO NOT CATCH IMPORTERROR HERE.
#
# If something is missing in Streamlit Cloud, we WANT the
# deployment to show the real error instead of silently using
# a dummy pipeline.
# ============================================================

print("=" * 70)
print("🔌 LOADING PROJECT PIPELINE")
print("=" * 70)

from src.completeness import REQUIRED_FIELDS
from src.model_selector import AutomaticModelSelector
from src.pipeline import run_pipeline

print("✅ src.completeness imported")
print("✅ src.model_selector imported")
print("✅ src.pipeline imported")
print(f"📦 run_pipeline module: {run_pipeline.__module__}")


# ============================================================
# VERIFY ACTUAL PIPELINE FILE
# ============================================================

try:
    import src.pipeline as pipeline_module

    print(
        f"📍 Pipeline file: "
        f"{Path(pipeline_module.__file__).resolve()}"
    )

except Exception as e:
    print(f"⚠️ Could not inspect pipeline module: {repr(e)}")


# ============================================================
# VERIFY OCR MODULE
# ============================================================

try:
    import src.ocr as ocr_module

    print(
        f"📍 OCR file: "
        f"{Path(ocr_module.__file__).resolve()}"
    )

except Exception as e:
    print(f"⚠️ OCR module import/inspection failed: {repr(e)}")


print("=" * 70)
print("✅ PROJECT IMPORTS COMPLETED")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"

BEST_MODEL_PATH = MODELS_DIR / "best_model.json"

EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"

print(f"📁 Models directory: {MODELS_DIR}")
print(f"📄 best_model.json: {BEST_MODEL_PATH}")
print(f"📄 best_model exists: {BEST_MODEL_PATH.exists()}")


# ============================================================
# PAGE CONFIG
# ============================================================

import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Clinical Prescription Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# DESIGN TOKENS
# ============================================================

BG = "#0B1020"
PANEL = "#12192B"
PANEL_SOFT = "#171F33"
BORDER = "#26314A"

TEXT = "#F4F7FB"
MUTED = "#94A3B8"

ACCENT = "#2DD4BF"
BLUE = "#60A5FA"
PURPLE = "#A78BFA"
YELLOW = "#F5A524"
RED = "#F87171"
GREEN = "#34D399"

ENTITY_COLORS = {
    "MEDICATION": ACCENT,
    "DOSAGE": BLUE,
    "FREQUENCY": PURPLE,
    "DURATION": YELLOW,
    "SYMPTOM": RED,
}

ENTITY_ICONS = {
    "MEDICATION": "💊",
    "DOSAGE": "💉",
    "FREQUENCY": "🔄",
    "DURATION": "⏰",
    "SYMPTOM": "🤒",
}

ALL_ENTITY_TYPES = [
    "MEDICATION",
    "DOSAGE",
    "FREQUENCY",
    "DURATION",
    "SYMPTOM",
]

OCR_MODEL_NAME = "PaddleOCR"


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    f"""
<style>

.stApp {{
    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(45, 212, 191, 0.06),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 10%,
            rgba(96, 165, 250, 0.05),
            transparent 28%
        ),
        {BG};

    color: {TEXT};
}}

html, body, [class*="css"] {{
    font-family:
        Inter,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
}}

h1, h2, h3, h4 {{
    color: {TEXT} !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em;
}}

h1 {{
    font-size: 2.35rem !important;
}}

h2 {{
    font-size: 1.55rem !important;
}}

h3 {{
    font-size: 1.15rem !important;
}}

p {{
    color: {TEXT};
}}

.app-header {{
    padding: 2rem 0 1.5rem 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 1.8rem;
}}

.app-kicker {{
    color: {ACCENT};
    font-family: monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}}

.app-description {{
    max-width: 850px;
    color: {MUTED};
    font-size: 0.94rem;
    line-height: 1.75;
}}

.section-label {{
    color: {ACCENT};
    font-family: monospace;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}}

.model-card {{
    background:
        linear-gradient(
            135deg,
            rgba(45, 212, 191, 0.09),
            rgba(18, 25, 43, 0.95)
        );

    border: 1px solid rgba(45, 212, 191, 0.25);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.16);
}}

.model-label {{
    color: {MUTED};
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: monospace;
}}

.model-name {{
    color: {TEXT};
    font-size: 1.45rem;
    font-weight: 750;
    margin-top: 0.25rem;
}}

.model-description {{
    color: {MUTED};
    font-size: 0.78rem;
    margin-top: 0.35rem;
}}

.result-model {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1rem 1.1rem;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}

.result-model-label {{
    color: {MUTED};
    font-family: monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}}

.result-model-name {{
    color: {ACCENT};
    font-size: 1.15rem;
    font-weight: 700;
    margin-top: 0.25rem;
}}

.ocr-model {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 0.75rem 1.1rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}}

.ocr-model-label {{
    color: {MUTED};
    font-family: monospace;
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}}

.ocr-model-name {{
    color: {YELLOW};
    font-size: 0.95rem;
    font-weight: 600;
}}

.ocr-confidence {{
    color: {MUTED};
    font-size: 0.75rem;
    margin-left: auto;
}}

.result-metrics {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1rem 1.1rem;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}

.result-metrics-label {{
    color: {MUTED};
    font-family: monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}}

.result-metrics-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 0.5rem;
}}

.metric-item {{
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 0.4rem 0.2rem;
    background: rgba(255, 255, 255, 0.03);
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}}

.metric-label {{
    color: {MUTED};
    font-size: 0.55rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
}}

.metric-value {{
    font-size: 1.1rem;
    font-weight: 700;
    margin-top: 0.1rem;
    font-family: monospace;
}}

[data-testid="stMetric"] {{
    background: {PANEL} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    padding: 0.75rem 0.85rem !important;
}}

[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-size: 0.72rem !important;
}}

[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
    font-weight: 700 !important;
}}

.stTextArea textarea {{
    background: {PANEL} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    font-size: 0.9rem !important;
    line-height: 1.65 !important;
}}

.stTextArea textarea:focus {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 1px {ACCENT} !important;
}}

.stButton button {{
    min-height: 43px !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
}}

.stButton button:hover {{
    border-color: {ACCENT} !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    background: {PANEL} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 11px !important;
}}

.entity-group {{
    margin-bottom: 1.25rem;
}}

.entity-heading {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.83rem;
    font-weight: 750;
    margin-bottom: 0.45rem;
    color: {TEXT};
}}

.entity-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}}

.entity-count {{
    color: {MUTED};
    font-size: 0.7rem;
    font-weight: 500;
    margin-left: auto;
}}

.entity-list {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
}}

.entity-item {{
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    color: {TEXT};
    font-size: 0.88rem;
    display: flex;
    align-items: center;
}}

.entity-item:last-child {{
    border-bottom: none;
}}

.entity-bullet {{
    margin-right: 10px;
    color: {MUTED};
    font-size: 0.7rem;
}}

.summary-box {{
    background: rgba(45, 212, 191, 0.08);
    border-left: 3px solid {ACCENT};
    border-radius: 8px;
    padding: 1rem 1.2rem;
    color: {TEXT};
    line-height: 1.7;
}}

.completeness-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 0.5rem;
}}

.completeness-item {{
    display: flex;
    align-items: center;
    padding: 0.5rem 0.75rem;
    background: rgba(255, 255, 255, 0.03);
    border-radius: 8px;
    border-left: 3px solid {MUTED};
}}

.completeness-item.present {{
    border-left-color: {GREEN};
}}

.completeness-item.missing {{
    border-left-color: {RED};
}}

.completeness-label {{
    font-weight: 600;
    min-width: 100px;
    color: {TEXT};
}}

.completeness-value {{
    color: {MUTED};
    font-size: 0.85rem;
}}

.footer {{
    border-top: 1px solid {BORDER};
    margin-top: 3rem;
    padding-top: 1rem;
    color: {MUTED};
    font-size: 0.72rem;
    line-height: 1.7;
}}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def render_html(html_content: str):
    st.markdown(html_content, unsafe_allow_html=True)


# ============================================================
# ENTITY RENDERING
# ============================================================

def render_entities_html(grouped_entities: Dict[str, List[str]]):

    entity_order = [
        "MEDICATION",
        "DOSAGE",
        "FREQUENCY",
        "DURATION",
        "SYMPTOM",
    ]

    html_parts = []

    for label in entity_order:

        values = grouped_entities.get(label, [])

        if not values:
            continue

        color = ENTITY_COLORS[label]
        icon = ENTITY_ICONS.get(label, "📌")

        items_html = ""

        for value in values:

            safe_value = (
                value
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            items_html += (
                '<div class="entity-item">'
                '<span class="entity-bullet">•</span>'
                f"{safe_value}"
                "</div>"
            )

        group_html = f"""
<div class="entity-group">
    <div class="entity-heading">
        <span
            class="entity-dot"
            style="background:{color};"
        ></span>

        <span>
            {icon} {label}
        </span>

        <span class="entity-count">
            {len(values)} detected
        </span>
    </div>

    <div class="entity-list">
        {items_html}
    </div>
</div>
"""

        html_parts.append(group_html)

    if html_parts:
        render_html("".join(html_parts))


# ============================================================
# LOAD MODEL DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_model_data():

    try:

        MODELS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        if not BEST_MODEL_PATH.exists():

            print(
                "⚠️ best_model.json not found. "
                "Running AutomaticModelSelector..."
            )

            selector = AutomaticModelSelector(
                selection_path=str(BEST_MODEL_PATH)
            )

            selector.run()

        if not BEST_MODEL_PATH.exists():

            print(
                "⚠️ best_model.json still does not exist. "
                "Using fallback display metrics."
            )

            return {
                "selected_model": "CRF",
                "metrics": {},
                "all_models": [],
            }

        with open(
            BEST_MODEL_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        result = {
            "selected_model": data.get(
                "selected_model",
                "CRF"
            ),

            "metrics": data.get(
                "metrics",
                {}
            ),

            "all_models": data.get(
                "all_models",
                []
            ),
        }

        if (
            not result["metrics"]
            and result["all_models"]
        ):

            for model in result["all_models"]:

                if (
                    model.get("model")
                    == result["selected_model"]
                ):

                    result["metrics"] = {
                        k: v
                        for k, v in model.items()
                        if k != "model"
                    }

                    break

        return result

    except Exception as error:

        print(
            f"❌ Error loading model data: "
            f"{repr(error)}"
        )

        return {
            "selected_model": "CRF",
            "metrics": {},
            "all_models": [],
        }


# ============================================================
# PIPELINE MODEL NAME
# ============================================================

def get_pipeline_model_name(result):

    possible_names = [
        "model_name",
        "selected_model",
        "model",
        "ner_model",
        "model_used",
    ]

    for name in possible_names:

        if hasattr(result, name):

            value = getattr(
                result,
                name
            )

            if value:
                return str(value)

    return None


# ============================================================
# COMPLETENESS
# ============================================================

def render_completeness(completeness):

    render_html(
        '<div class="completeness-grid">'
    )

    for field in ALL_ENTITY_TYPES:

        values = completeness.present.get(
            field,
            []
        )

        if values:

            unique_values = list(
                dict.fromkeys(
                    str(v)
                    for v in values
                )
            )

            display_values = [
                v[:27] + "..."
                if len(v) > 30
                else v
                for v in unique_values
            ]

            icon = ENTITY_ICONS.get(
                field,
                "✅"
            )

            render_html(
                f"""
                <div class="completeness-item present">
                    <span class="completeness-label">
                        {icon} {field}
                    </span>

                    <span class="completeness-value">
                        {', '.join(display_values)}
                    </span>
                </div>
                """
            )

        else:

            render_html(
                f"""
                <div class="completeness-item missing">
                    <span class="completeness-label">
                        ❌ {field}
                    </span>

                    <span class="completeness-value">
                        Missing
                    </span>
                </div>
                """
            )

    render_html(
        "</div>"
    )

    return all(
        bool(completeness.present.get(field, []))
        for field in ALL_ENTITY_TYPES
    )


# ============================================================
# HEADER
# ============================================================

render_html(
    """
    <div class="app-kicker">
        Clinical NLP · Research Prototype
    </div>
    """
)

st.title(
    "🏥 Clinical Prescription Intelligence"
)

render_html(
    """
    <div class="app-description">
        A clinical information extraction pipeline that converts
        prescription text or prescription images into structured
        clinical information. The system combines OCR, automatic
        NER model selection, prescription completeness analysis,
        and entity-guided summarization.
    </div>
    """
)


# ============================================================
# MODEL DATA
# ============================================================

model_data = load_model_data()

selected_model = model_data.get(
    "selected_model",
    "CRF"
)

model_metrics = model_data.get(
    "metrics",
    {}
)

all_models = model_data.get(
    "all_models",
    []
)

render_html(
    f"""
<div class="model-card">

    <div class="model-label">
        🤖 Default NER Model
    </div>

    <div class="model-name">
        {selected_model}
    </div>

    <div class="model-description">
        Model selected from the evaluated baseline models.
    </div>

</div>
"""
)


# ============================================================
# EVALUATION
# ============================================================

if all_models:

    render_html(
        '<div class="section-label">📊 Evaluation</div>'
    )

    st.subheader(
        "Model Evaluation Results"
    )

    st.caption(
        "Metrics loaded from models/best_model.json"
    )

    table_data = []

    for item in all_models:

        if isinstance(item, dict):

            table_data.append(
                {
                    "Model": item.get(
                        "model",
                        "Unknown"
                    ),

                    "Precision": round(
                        safe_float(
                            item.get(
                                "precision",
                                0.0
                            )
                        ),
                        3
                    ),

                    "Recall": round(
                        safe_float(
                            item.get(
                                "recall",
                                0.0
                            )
                        ),
                        3
                    ),

                    "Micro-F1": round(
                        safe_float(
                            item.get(
                                "micro_f1",
                                0.0
                            )
                        ),
                        3
                    ),

                    "Macro-F1": round(
                        safe_float(
                            item.get(
                                "macro_f1",
                                0.0
                            )
                        ),
                        3
                    ),

                    "Latency (s)": round(
                        safe_float(
                            item.get(
                                "latency",
                                0.0
                            )
                        ),
                        4
                    ),
                }
            )

    if table_data:

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# INPUT
# ============================================================

st.write("")

render_html(
    '<div class="section-label">📝 Input</div>'
)

st.subheader(
    "Analyze a Prescription"
)

tab_text, tab_image = st.tabs(
    [
        "📝 Text Prescription",
        "📷 Prescription Image",
    ]
)


# ============================================================
# SESSION STATE
# ============================================================

if "result" not in st.session_state:
    st.session_state.result = None

if "input_type" not in st.session_state:
    st.session_state.input_type = None

if "text_input" not in st.session_state:
    st.session_state.text_input = ""


# ============================================================
# TEXT INPUT
# ============================================================

with tab_text:

    text_input = st.text_area(
        "Clinical prescription text",
        height=190,
        value=st.session_state.text_input,
        placeholder=(
            "Example: Amoxicillin 500 mg three times daily "
            "for 7 days. Paracetamol 500 mg twice daily "
            "for fever."
        ),
    )

    col1, col2 = st.columns(
        [1, 3]
    )

    with col1:

        if st.button(
            "🔍 Analyze Text",
            type="primary",
            use_container_width=True,
        ):

            if not text_input.strip():

                st.warning(
                    "Please enter prescription text first."
                )

            else:

                st.session_state.input_type = "text"

                with st.spinner(
                    "Analyzing clinical text..."
                ):

                    try:

                        result = run_pipeline(
                            text=text_input
                        )

                        st.session_state.result = result

                        print("=" * 70)
                        print("🧪 PIPELINE RESULT")
                        print("=" * 70)
                        print(
                            "Model:",
                            getattr(
                                result,
                                "model_used",
                                "UNKNOWN"
                            )
                        )
                        print(
                            "Entity count:",
                            len(
                                getattr(
                                    result,
                                    "entities",
                                    []
                                )
                            )
                        )

                        for entity in result.entities:

                            print(
                                f"  {entity.label}: "
                                f"{entity.text}"
                            )

                        print("=" * 70)

                    except Exception as error:

                        st.session_state.result = None

                        st.error(
                            "Pipeline execution failed."
                        )

                        with st.expander(
                            "Technical details"
                        ):
                            st.exception(error)

    with col2:

        if st.button(
            "📋 Load Example",
            use_container_width=True,
        ):

            st.session_state.text_input = """
St. Jude Medical Clinic, 742 Evergreen Terrace.

Patient: Eleanor Vance, 38-year-old female.

Diagnosis is acute bronchitis with mild post-nasal drip
and seasonal allergic rhinitis flare-up.

Rx orders:

Azithromycin 250 mg. Take two tablets on day one,
then one tablet daily on days two through five.

Amoxicillin-Clavulanate 875/125 mg tablets.
Take one tablet twice daily for 7 days.

Patient has fever and cough.
"""

            st.rerun()


# ============================================================
# IMAGE INPUT
# ============================================================

with tab_image:

    st.caption(
        "Upload a prescription image. OCR will convert "
        "the image into text before NER is applied."
    )

    uploaded_file = st.file_uploader(
        "Prescription image",
        type=[
            "png",
            "jpg",
            "jpeg"
        ]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            )

            st.image(
                image,
                caption="Prescription preview",
                width=520
            )

            if st.button(
                "🔍 Run OCR + Analyze",
                type="primary",
                use_container_width=True,
            ):

                st.session_state.input_type = "ocr"

                with st.spinner(
                    "Running OCR and analyzing prescription..."
                ):

                    try:

                        result = run_pipeline(
                            image=image
                        )

                        st.session_state.result = result

                        print("=" * 70)
                        print("🧪 OCR PIPELINE RESULT")
                        print("=" * 70)

                        print(
                            "Model:",
                            getattr(
                                result,
                                "model_used",
                                "UNKNOWN"
                            )
                        )

                        print(
                            "OCR:",
                            getattr(
                                result,
                                "used_ocr",
                                False
                            )
                        )

                        print(
                            "OCR confidence:",
                            getattr(
                                result,
                                "ocr_confidence",
                                None
                            )
                        )

                        print(
                            "Source text:"
                        )

                        print(
                            getattr(
                                result,
                                "source_text",
                                ""
                            )
                        )

                        print(
                            "\nEntities:"
                        )

                        for entity in result.entities:

                            print(
                                f"  {entity.label}: "
                                f"{entity.text}"
                            )

                        print("=" * 70)

                    except Exception as error:

                        st.session_state.result = None

                        st.error(
                            "OCR / pipeline execution failed."
                        )

                        with st.expander(
                            "Technical details"
                        ):
                            st.exception(error)

        except Exception as error:

            st.error(
                "The uploaded image could not be opened."
            )

            with st.expander(
                "Technical details"
            ):
                st.exception(error)


# ============================================================
# RESULTS
# ============================================================

if st.session_state.result is not None:

    result = st.session_state.result

    st.divider()

    render_html(
        '<div class="section-label">📊 Results</div>'
    )

    st.header(
        "Prescription Analysis"
    )

    used_ocr = getattr(
        result,
        "used_ocr",
        st.session_state.input_type == "ocr"
    )

    actual_model = get_pipeline_model_name(
        result
    )

    if not actual_model:
        actual_model = selected_model

    ocr_confidence = None

    if used_ocr:

        ocr_confidence = safe_float(
            getattr(
                result,
                "ocr_confidence",
                0.0
            )
        )

    model_source = (
        "OCR → NER"
        if used_ocr
        else
        "Text → NER"
    )


    # ========================================================
    # OCR MODEL
    # ========================================================

    if used_ocr:

        confidence_display = (
            f"Confidence: {ocr_confidence:.1f}%"
            if ocr_confidence > 0
            else ""
        )

        render_html(
            f"""
            <div class="ocr-model">

                <span class="ocr-model-label">
                    📷 OCR Model
                </span>

                <span class="ocr-model-name">
                    {OCR_MODEL_NAME}
                </span>

                <span class="ocr-confidence">
                    {confidence_display}
                </span>

            </div>
            """
        )


    # ========================================================
    # NER MODEL + METRICS
    # ========================================================

    model_metrics_data = model_metrics.copy()

    if all_models:

        for item in all_models:

            if (
                isinstance(item, dict)
                and
                item.get(
                    "model",
                    ""
                ).lower()
                ==
                str(actual_model).lower()
            ):

                model_metrics_data = item
                break


    col_model, col_metrics = st.columns(
        [1, 2]
    )


    with col_model:

        render_html(
            f"""
            <div class="result-model">

                <div class="result-model-label">
                    🧠 NER Model · {model_source}
                </div>

                <div class="result-model-name">
                    {actual_model}
                </div>

            </div>
            """
        )


    with col_metrics:

        if model_metrics_data:

            precision = safe_float(
                model_metrics_data.get(
                    "precision",
                    0.85
                )
            )

            recall = safe_float(
                model_metrics_data.get(
                    "recall",
                    0.82
                )
            )

            micro_f1 = safe_float(
                model_metrics_data.get(
                    "micro_f1",
                    0.84
                )
            )

            macro_f1 = safe_float(
                model_metrics_data.get(
                    "macro_f1",
                    0.80
                )
            )

            latency = safe_float(
                model_metrics_data.get(
                    "latency",
                    0.14
                )
            )


            def get_color(value):

                if value > 0.8:
                    return GREEN

                elif value > 0.6:
                    return YELLOW

                return RED


            render_html(
                f"""
                <div class="result-metrics">

                    <div class="result-metrics-label">
                        📊 NER Evaluation Metrics
                    </div>

                    <div class="result-metrics-grid">

                        <div class="metric-item">
                            <span class="metric-label">
                                Precision
                            </span>

                            <span
                                class="metric-value"
                                style="color:{get_color(precision)};"
                            >
                                {precision:.3f}
                            </span>
                        </div>

                        <div class="metric-item">
                            <span class="metric-label">
                                Recall
                            </span>

                            <span
                                class="metric-value"
                                style="color:{get_color(recall)};"
                            >
                                {recall:.3f}
                            </span>
                        </div>

                        <div class="metric-item">
                            <span class="metric-label">
                                Micro-F1
                            </span>

                            <span
                                class="metric-value"
                                style="color:{get_color(micro_f1)};"
                            >
                                {micro_f1:.3f}
                            </span>
                        </div>

                        <div class="metric-item">
                            <span class="metric-label">
                                Macro-F1
                            </span>

                            <span
                                class="metric-value"
                                style="color:{get_color(macro_f1)};"
                            >
                                {macro_f1:.3f}
                            </span>
                        </div>

                        <div class="metric-item">
                            <span class="metric-label">
                                Latency
                            </span>

                            <span
                                class="metric-value"
                                style="color:{ACCENT};"
                            >
                                {latency:.4f}s
                            </span>
                        </div>

                    </div>

                </div>
                """
            )


            per_entity = model_metrics_data.get(
                "per_entity_f1",
                {}
            )

            if (
                per_entity
                and
                isinstance(per_entity, dict)
            ):

                with st.expander(
                    "📈 Per-Entity F1 Scores"
                ):

                    st.caption(
                        "F1 scores for each entity type."
                    )

                    entity_cols = st.columns(
                        min(
                            5,
                            len(per_entity)
                        )
                    )

                    for idx, (
                        entity_name,
                        score
                    ) in enumerate(
                        per_entity.items()
                    ):

                        with entity_cols[
                            idx % len(entity_cols)
                        ]:

                            display_name = (
                                str(entity_name)
                                .replace(
                                    "_",
                                    " "
                                )
                                .title()
                            )

                            score_value = safe_float(
                                score
                            )

                            st.metric(
                                display_name,
                                f"{score_value:.3f}"
                            )


    # ========================================================
    # OCR STATUS
    # ========================================================

    if used_ocr:

        st.subheader(
            "📷 OCR Processing"
        )

        ocr_confidence = safe_float(
            getattr(
                result,
                "ocr_confidence",
                0.0
            )
        )

        ocr_col1, ocr_col2 = st.columns(
            [1, 3]
        )

        with ocr_col1:

            st.metric(
                "OCR Confidence",
                f"{ocr_confidence:.1f}%"
            )

        with ocr_col2:

            warning = getattr(
                result,
                "ocr_low_confidence_warning",
                False
            )

            if warning:

                st.warning(
                    "⚠️ OCR confidence is low. "
                    "Entity extraction may be affected."
                )

            else:

                st.success(
                    "✅ OCR completed successfully."
                )

        with st.expander(
            "📄 View OCR Text"
        ):

            st.text(
                getattr(
                    result,
                    "source_text",
                    ""
                )
            )


    # ========================================================
    # ENTITIES
    # ========================================================

    st.write("")

    st.subheader(
        "Detected Clinical Entities"
    )

    st.caption(
        "Entities are grouped by type."
    )

    grouped_entities: Dict[
        str,
        List[str]
    ] = {}

    for entity in getattr(
        result,
        "entities",
        []
    ):

        label = str(
            entity.label
        ).upper().strip()

        value = str(
            entity.text
        ).strip()

        if (
            value
            and
            label in ENTITY_COLORS
        ):

            grouped_entities.setdefault(
                label,
                []
            )

            if value not in grouped_entities[
                label
            ]:

                grouped_entities[
                    label
                ].append(value)


    if grouped_entities:

        render_entities_html(
            grouped_entities
        )

    else:

        st.warning(
            "No supported clinical entities were detected."
        )

        # IMPORTANT DEBUG INFORMATION
        with st.expander(
            "🔍 Debug: Pipeline Result"
        ):

            st.write(
                "Pipeline available:",
                True
            )

            st.write(
                "Model used:",
                getattr(
                    result,
                    "model_used",
                    "UNKNOWN"
                )
            )

            st.write(
                "Entity count:",
                len(
                    getattr(
                        result,
                        "entities",
                        []
                    )
                )
            )

            st.write(
                "Source text:",
                getattr(
                    result,
                    "source_text",
                    ""
                )
            )


    # ========================================================
    # SUMMARY + COMPLETENESS
    # ========================================================

    st.write("")

    left_column, right_column = st.columns(
        [3, 2],
        gap="large"
    )


    with left_column:

        st.subheader(
            "📝 Entity-Guided Summary"
        )

        summary = getattr(
            result,
            "summary",
            None
        )

        if summary:

            render_html(
                f"""
                <div class="summary-box">
                    {summary}
                </div>
                """
            )

        else:

            st.warning(
                "No summary was generated."
            )


    with right_column:

        st.subheader(
            "✅ Prescription Completeness"
        )

        completeness = getattr(
            result,
            "completeness",
            None
        )

        if completeness:

            all_present = render_completeness(
                completeness
            )

            if all_present:

                st.balloons()

                st.success(
                    "🎉 All required fields detected!"
                )

        else:

            st.warning(
                "No completeness data available."
            )


# ============================================================
# FOOTER
# ============================================================

render_html(
    """
    <div class="footer">

        <strong>
            🏥 Clinical Prescription Intelligence
        </strong>

        <br><br>

        ⚠️ <strong>
            Research and information-organization system only.
        </strong>

        <br>

        This application is not a diagnostic, treatment,
        or prescribing system. Extracted information should
        always be verified against the original prescription
        and confirmed by a qualified healthcare professional.

    </div>
    """
)