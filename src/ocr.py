"""
Clinical Prescription OCR
=========================

Purpose
-------

This module provides OCR for:

1. Printed prescriptions
   -> Tesseract

2. Handwritten prescriptions
   -> Line segmentation
   -> Fine-tuned TrOCR recognition
   -> Conservative validation

3. Optional experimental Donut prescription OCR

Architecture
------------

OCR TRANSCRIBES.
NER IDENTIFIES.
MEDICATION VALIDATION VALIDATES.

Printed OCR remains Tesseract-based.

Handwritten OCR is handled separately because handwritten
prescriptions are better treated as line-level handwriting
recognition rather than ordinary document OCR.

The handwriting recognizer loads the fine-tuned TrOCR model
directly from Hugging Face.

IMPORTANT
---------

BioBERT is NOT an OCR model.

The BioBERT model used by this project belongs to the NER
pipeline and must not be loaded with TrOCRProcessor or
VisionEncoderDecoderModel.

This project is for research/educational use only.
It is NOT a clinical diagnostic or prescription-verification
system.
"""


# =====================================================================
# IMPORTS
# =====================================================================

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple
import os
import platform
import re
import time

# =====================================================================
# OPENCV LAZY LOADING - FIX FOR DEPLOYMENT
# =====================================================================

# Try to import cv2, but don't fail if not available
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("⚠️ OpenCV not available. Install opencv-python-headless for full functionality.")
    
    # Create a dummy cv2 module to prevent AttributeErrors
    class DummyCV2:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    
    cv2 = DummyCV2()

import numpy as np

from PIL import Image

# =====================================================================
# TESSERACT CONFIGURATION
# =====================================================================

# Try to import pytesseract with fallback
try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False
    pytesseract = None
    print("⚠️ Tesseract not available. OCR will not work.")


# =====================================================================
# OPTIONAL PROJECT IMPORTS
# =====================================================================

try:
    from src.ner_highlighter import (
        extract_grounded_entities,
        highlight_terminal,
    )

except ImportError:
    extract_grounded_entities = None
    highlight_terminal = None


# =====================================================================
# TESSERACT CONFIGURATION
# =====================================================================

if HAS_TESSERACT and platform.system() == "Windows":

    _common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"D:\Tesseract\tesseract.exe",
    ]

    for _path in _common_paths:

        if os.path.exists(_path):

            pytesseract.pytesseract.tesseract_cmd = _path
            break

elif HAS_TESSERACT:
    # Linux/macOS
    pytesseract.pytesseract.tesseract_cmd = "tesseract"


# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


# =====================================================================
# HUGGING FACE MODELS
# =====================================================================

# IMPORTANT:
#
# Put the Hugging Face repository ID of your ACTUAL fine-tuned
# TrOCR model here.
#
# DO NOT put:
#
#     Kashaf23/clinical-prescription-biobert
#
# here.
#
# BioBERT is an NER model, not an OCR model.
#
# Example:
#
# FINE_TUNED_OCR_MODEL = "your-huggingface-username/your-trocr-model"
#
# ---------------------------------------------------------------------

FINE_TUNED_OCR_MODEL = os.getenv(
    "FINE_TUNED_OCR_MODEL",
    "YOUR_HUGGINGFACE_TROCR_MODEL",
)


# =====================================================================
# NER MODEL
# =====================================================================

# BioBERT belongs to the NER pipeline.
# It is intentionally kept separate from OCR.

NER_MODEL = (
    "Kashaf23/clinical-prescription-biobert"
)


# =====================================================================
# OPTIONAL GENERAL TrOCR FALLBACK
# =====================================================================

GENERAL_HANDWRITING_TROCR_MODEL = (
    "microsoft/trocr-small-handwritten"
)


# =====================================================================
# EXPERIMENTAL DONUT MODEL
# =====================================================================

HANDWRITING_PRESCRIPTION_MODEL = (
    "chinmays18/medical-prescription-ocr"
)


# =====================================================================
# OPTIONAL MEDICAL TrOCR
# =====================================================================

MEDICAL_TROCR_MODEL = (
    "khedim/Medical-Prescription-OCR"
)


# =====================================================================
# OCR WORD
# =====================================================================

@dataclass
class OCRWord:

    text: str

    confidence: float

    left: int = 0

    top: int = 0

    width: int = 0

    height: int = 0


# =====================================================================
# OCR RESULT
# =====================================================================

@dataclass
class OCRResult:

    text: str

    mean_confidence: float

    n_words: int

    engine: str = "tesseract"

    inference_time: float = 0.0

    quality_score: float = 0.0

    preprocessing: str = ""

    psm: int = 6

    words: List[OCRWord] = field(
        default_factory=list
    )

    reliability: str = "unknown"

    agreement_score: float = 0.0


# =====================================================================
# IMAGE QUALITY
# =====================================================================

@dataclass
class ImageQuality:

    width: int

    height: int

    blur_score: float

    brightness: float

    contrast: float

    quality_score: float

    usable: bool


def assess_image_quality(
    image: Image.Image,
) -> ImageQuality:
    """Assess image quality using OpenCV (if available)."""
    
    img = np.array(
        image.convert("L")
    )

    height, width = img.shape
    
    # Default values if cv2 not available
    blur_score = 0.0
    brightness = float(np.mean(img))
    contrast = float(np.std(img))
    
    # Only compute blur score if cv2 is available
    if HAS_CV2:
        try:
            blur_score = float(
                cv2.Laplacian(
                    img,
                    cv2.CV_64F,
                ).var()
            )
        except Exception:
            blur_score = 0.0

    min_dimension = min(
        width,
        height,
    )

    # ---------------------------------------------------------------
    # Resolution
    # ---------------------------------------------------------------

    if min_dimension >= 1600:
        resolution_quality = 1.0

    elif min_dimension >= 1000:
        resolution_quality = 0.90

    elif min_dimension >= 700:
        resolution_quality = 0.80

    elif min_dimension >= 500:
        resolution_quality = 0.70

    elif min_dimension >= 350:
        resolution_quality = 0.55

    else:
        resolution_quality = 0.35

    # ---------------------------------------------------------------
    # Blur
    # ---------------------------------------------------------------

    if blur_score >= 1000:
        blur_quality = 1.0

    elif blur_score >= 500:
        blur_quality = 0.90

    elif blur_score >= 200:
        blur_quality = 0.80

    elif blur_score >= 80:
        blur_quality = 0.65

    elif blur_score >= 40:
        blur_quality = 0.45

    else:
        blur_quality = 0.20

    # ---------------------------------------------------------------
    # Contrast
    # ---------------------------------------------------------------

    contrast_quality = min(
        contrast / 60.0,
        1.0,
    )

    # ---------------------------------------------------------------
    # Brightness
    # ---------------------------------------------------------------

    if 70 <= brightness <= 220:
        brightness_quality = 1.0

    elif 50 <= brightness <= 240:
        brightness_quality = 0.75

    else:
        brightness_quality = 0.55

    # ---------------------------------------------------------------
    # Final quality
    # ---------------------------------------------------------------

    quality_score = (
        0.20 * resolution_quality
        + 0.40 * blur_quality
        + 0.25 * contrast_quality
        + 0.15 * brightness_quality
    )

    usable = (
        width >= 250
        and height >= 250
        and blur_score >= 20
        and contrast >= 10
    )

    return ImageQuality(
        width=width,
        height=height,
        blur_score=blur_score,
        brightness=brightness,
        contrast=contrast,
        quality_score=quality_score,
        usable=usable,
    )


# =====================================================================
# OCR NORMALIZATION
# =====================================================================

def clean_dosage_ocr_errors(
    text: str,
) -> str:

    pattern = re.compile(
        r"\b"
        r"([0-9OoSsIl]{1,4}"
        r"(?:\.[0-9OoSsIl]{1,2})?)"
        r"(\s?)"
        r"(mg|mcg|ml|g|iu|units?)"
        r"\b",
        re.IGNORECASE,
    )

    def fix_match(match):

        number = match.group(1)

        spacing = match.group(2)

        unit = match.group(3)

        number = (
            number
            .replace("O", "0")
            .replace("o", "0")
            .replace("S", "5")
            .replace("s", "5")
            .replace("I", "1")
            .replace("l", "1")
        )

        return (
            number
            + spacing
            + unit
        )

    return pattern.sub(
        fix_match,
        text,
    )


def normalize_ocr_text(
    text: str,
) -> str:

    if not text:
        return ""

    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    text = clean_dosage_ocr_errors(
        text
    )

    return text.strip()


# =====================================================================
# NORMALIZATION HELPERS
# =====================================================================

def normalize_word(
    word: str,
) -> str:

    word = word.lower()

    word = re.sub(
        r"[^a-z0-9]",
        "",
        word,
    )

    return word


def normalize_for_similarity(
    text: str,
) -> str:

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# =====================================================================
# LEVENSHTEIN
# =====================================================================

def levenshtein_distance(
    a: str,
    b: str,
) -> int:

    a = normalize_word(a)

    b = normalize_word(b)

    if not a:
        return len(b)

    if not b:
        return len(a)

    previous = list(
        range(len(b) + 1)
    )

    for i, ca in enumerate(
        a,
        start=1,
    ):

        current = [i]

        for j, cb in enumerate(
            b,
            start=1,
        ):

            insert_cost = (
                current[j - 1] + 1
            )

            delete_cost = (
                previous[j] + 1
            )

            replace_cost = (
                previous[j - 1]
                + (ca != cb)
            )

            current.append(
                min(
                    insert_cost,
                    delete_cost,
                    replace_cost,
                )
            )

        previous = current

    return previous[-1]


def similarity(
    a: str,
    b: str,
) -> float:

    a_norm = normalize_word(a)

    b_norm = normalize_word(b)

    if not a_norm or not b_norm:
        return 0.0

    distance = levenshtein_distance(
        a_norm,
        b_norm,
    )

    max_length = max(
        len(a_norm),
        len(b_norm),
    )

    return 1.0 - (
        distance / max_length
    )


# =====================================================================
# WORD OVERLAP
# =====================================================================

def word_overlap(
    text_a: str,
    text_b: str,
) -> float:

    words_a = [
        normalize_word(w)
        for w in text_a.split()
        if normalize_word(w)
    ]

    words_b = [
        normalize_word(w)
        for w in text_b.split()
        if normalize_word(w)
    ]

    if not words_a or not words_b:
        return 0.0

    set_a = set(words_a)

    set_b = set(words_b)

    union = len(
        set_a | set_b
    )

    if union == 0:
        return 0.0

    return (
        len(set_a & set_b)
        / union
    )


# =====================================================================
# TEXT QUALITY
# =====================================================================

def text_quality_score(
    text: str,
) -> float:

    if not text:
        return 0.0

    words = text.split()

    if not words:
        return 0.0

    valid_words = 0

    for word in words:

        cleaned = normalize_word(
            word
        )

        if len(cleaned) >= 2:
            valid_words += 1

    word_ratio = (
        valid_words
        / len(words)
    )

    single_chars = sum(
        1
        for word in words
        if len(
            normalize_word(word)
        ) <= 1
    )

    garbage_penalty = (
        single_chars
        / len(words)
    )

    score = (
        0.75 * word_ratio
        + 0.25 * (
            1.0 - garbage_penalty
        )
    )

    return max(
        0.0,
        min(score, 1.0),
    )


# =====================================================================
# TESSERACT OCR FUNCTIONS (Only if tesseract is available)
# =====================================================================

def _cv2_available():
    """Check if OpenCV is available."""
    return HAS_CV2


def upscale_image(
    gray: np.ndarray,
) -> np.ndarray:
    """Upscale image using OpenCV (if available)."""
    if not HAS_CV2:
        return gray
        
    height, width = gray.shape

    if width < 800:
        scale = 3.0

    elif width < 1400:
        scale = 2.0

    else:
        scale = 1.0

    if scale == 1.0:
        return gray

    return cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )


def create_ocr_variants(
    image: Image.Image,
) -> List[Tuple[str, Image.Image]]:
    """Create OCR variants using OpenCV (if available)."""
    
    gray = np.array(
        image.convert("L")
    )

    gray = upscale_image(
        gray
    )

    variants = []
    
    # If OpenCV not available, just return the original image
    if not HAS_CV2:
        variants.append(
            (
                "grayscale + upscale",
                Image.fromarray(gray),
            )
        )
        return variants

    clean = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    )

    variants.append(
        (
            "grayscale + upscale",
            Image.fromarray(clean),
        )
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    clahe_img = clahe.apply(
        gray
    )

    variants.append(
        (
            "clahe + upscale",
            Image.fromarray(clahe_img),
        )
    )

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    variants.append(
        (
            "adaptive threshold",
            Image.fromarray(adaptive),
        )
    )

    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU,
    )

    variants.append(
        (
            "otsu threshold",
            Image.fromarray(otsu),
        )
    )

    return variants


def run_tesseract_variant(
    image: Image.Image,
    psm: int,
    preprocessing: str,
) -> OCRResult:
    """Run Tesseract on a single variant."""
    
    if not HAS_TESSERACT or pytesseract is None:
        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="tesseract_unavailable",
            preprocessing=preprocessing,
            reliability="failed",
        )

    start = time.perf_counter()

    config = (
        f"--oem 1 --psm {psm}"
    )

    text = pytesseract.image_to_string(
        image,
        config=config,
    )

    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    words = []

    confidences = []

    for i in range(
        len(data["text"])
    ):

        raw_word = data["text"][i]

        if not raw_word:
            continue

        word = raw_word.strip()

        if not word:
            continue

        try:
            confidence = float(
                data["conf"][i]
            )

        except (
            ValueError,
            TypeError,
        ):
            continue

        if confidence < 0:
            continue

        words.append(
            OCRWord(
                text=word,
                confidence=confidence,
                left=int(
                    data["left"][i]
                ),
                top=int(
                    data["top"][i]
                ),
                width=int(
                    data["width"][i]
                ),
                height=int(
                    data["height"][i]
                ),
            )
        )

        confidences.append(
            confidence
        )

    text = normalize_ocr_text(
        text
    )

    mean_confidence = (
        float(
            np.mean(
                confidences
            )
        )
        if confidences
        else 0.0
    )

    result = OCRResult(
        text=text,
        mean_confidence=mean_confidence,
        n_words=len(words),
        engine=f"tesseract_psm_{psm}",
        inference_time=(
            time.perf_counter()
            - start
        ),
        preprocessing=preprocessing,
        psm=psm,
        words=words,
    )

    result.quality_score = (
        calculate_candidate_score(
            result,
            0.0,
        )
    )

    return result


# =====================================================================
# TESSERACT SCORING
# =====================================================================

def calculate_candidate_score(
    result: OCRResult,
    agreement: float,
) -> float:

    if not result.text:
        return 0.0

    confidence_score = (
        result.mean_confidence
        / 100.0
    )

    quality = text_quality_score(
        result.text
    )

    word_count = result.n_words

    if word_count < 2:
        length_score = 0.20

    elif word_count <= 60:
        length_score = 1.0

    else:
        length_score = 0.70

    score = (
        0.35 * confidence_score
        + 0.30 * agreement
        + 0.25 * quality
        + 0.10 * length_score
    )

    return max(
        0.0,
        min(score, 1.0),
    )


def calculate_agreement(
    result: OCRResult,
    all_results: List[OCRResult],
) -> float:

    other_results = [
        r
        for r in all_results
        if r is not result
        and r.text
    ]

    if not other_results:
        return 0.0

    overlaps = [
        word_overlap(
            result.text,
            r.text,
        )
        for r in other_results
    ]

    overlaps.sort(
        reverse=True
    )

    strongest = overlaps[:2]

    if not strongest:
        return 0.0

    return float(
        np.mean(strongest)
    )


def rank_candidates(
    results: List[OCRResult],
) -> List[OCRResult]:

    if not results:
        return []

    for result in results:

        result.agreement_score = (
            calculate_agreement(
                result,
                results,
            )
        )

        result.quality_score = (
            calculate_candidate_score(
                result,
                result.agreement_score,
            )
        )

    return sorted(
        results,
        key=lambda r: r.quality_score,
        reverse=True,
    )


def select_best_candidate(
    results: List[OCRResult],
) -> OCRResult:

    if not results:

        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="ocr_failed",
            reliability="failed",
        )

    ranked = rank_candidates(
        results
    )

    best = ranked[0]

    if best.quality_score >= 0.75:
        reliability = "high"

    elif best.quality_score >= 0.55:
        reliability = "moderate"

    elif best.quality_score >= 0.35:
        reliability = "low"

    else:
        reliability = "very_low"

    best.reliability = reliability

    return best


def extract_text_tesseract_robust(
    image: Image.Image,
) -> OCRResult:
    """Extract text using Tesseract with multiple preprocessing variants."""
    
    if not HAS_TESSERACT or pytesseract is None:
        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="tesseract_unavailable",
            reliability="failed",
            quality_score=0.0,
        )

    start = time.perf_counter()

    variants = create_ocr_variants(
        image
    )

    results = []

    psm_modes = [
        6,
        11,
    ]

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TESSERACT CANDIDATE GENERATION"
    )

    print(
        "=" * 70
    )

    for preprocessing, variant in variants:

        for psm in psm_modes:

            print(
                f"Running OCR: "
                f"{preprocessing}, "
                f"PSM {psm}..."
            )

            result = run_tesseract_variant(
                variant,
                psm,
                preprocessing,
            )

            results.append(
                result
            )

    ranked = rank_candidates(
        results
    )

    print(
        "\nOCR candidates:"
    )

    for index, result in enumerate(
        ranked[:8],
        start=1,
    ):

        print(
            f"  {index}. "
            f"{result.engine} | "
            f"{result.preprocessing} | "
            f"confidence="
            f"{result.mean_confidence:.1f} | "
            f"words="
            f"{result.n_words} | "
            f"agreement="
            f"{result.agreement_score:.3f} | "
            f"score="
            f"{result.quality_score:.3f}"
        )

    best = select_best_candidate(
        results
    )

    best.inference_time = (
        time.perf_counter()
        - start
    )

    return best


def safe_ocr(
    image: Image.Image,
) -> OCRResult:
    """Run OCR with quality check."""
    
    quality = assess_image_quality(
        image
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "IMAGE QUALITY CHECK"
    )

    print(
        "=" * 70
    )

    print(
        f"Resolution: "
        f"{quality.width} x "
        f"{quality.height}"
    )

    print(
        f"Blur score: "
        f"{quality.blur_score:.2f}"
    )

    print(
        f"Brightness: "
        f"{quality.brightness:.2f}"
    )

    print(
        f"Contrast: "
        f"{quality.contrast:.2f}"
    )

    print(
        f"Quality score: "
        f"{quality.quality_score:.3f}"
    )

    if quality.usable:

        print(
            "\n✓ Image quality usable for OCR."
        )

    else:

        print(
            "\n⚠ Image quality is poor."
        )

        print(
            "OCR will still be attempted."
        )

    return extract_text_tesseract_robust(
        image
    )


# =====================================================================
# HANDWRITING IMAGE PREPARATION
# =====================================================================

def prepare_handwriting_image(
    image: Image.Image,
) -> Image.Image:

    image = image.convert("RGB")

    width, height = image.size

    max_dimension = 2400

    if max(width, height) > max_dimension:

        scale = (
            max_dimension
            / max(width, height)
        )

        new_width = max(
            1,
            int(width * scale)
        )

        new_height = max(
            1,
            int(height * scale)
        )

        image = image.resize(
            (
                new_width,
                new_height,
            ),
            Image.Resampling.LANCZOS,
        )

    return image


# =====================================================================
# HANDWRITING LINE SEGMENTATION
# =====================================================================

def detect_handwriting_lines(
    image: Image.Image,
) -> List[Image.Image]:
    """
    Detect horizontal handwriting regions using OpenCV (if available).
    """
    
    # If OpenCV not available, return empty list
    if not HAS_CV2:
        print("⚠️ OpenCV not available for handwriting line detection.")
        return []

    rgb = np.array(
        image.convert("RGB")
    )

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY,
    )

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2),
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
    )

    height, width = binary.shape

    row_pixels = np.sum(
        binary > 0,
        axis=1,
    )

    threshold = max(
        3,
        int(width * 0.003),
    )

    active_rows = (
        row_pixels >= threshold
    )

    regions = []

    start = None

    for y, active in enumerate(
        active_rows
    ):

        if active and start is None:

            start = y

        elif (
            not active
            and start is not None
        ):

            end = y

            if end - start >= 4:

                regions.append(
                    (
                        start,
                        end,
                    )
                )

            start = None

    if start is not None:

        regions.append(
            (
                start,
                height,
            )
        )

    if not regions:
        return []

    median_height = max(
        12,
        int(
            np.median(
                [
                    b - a
                    for a, b in regions
                ]
            )
        ),
    )

    merged_regions = []

    for region in regions:

        y1, y2 = region

        if not merged_regions:

            merged_regions.append(
                [y1, y2]
            )

            continue

        previous = (
            merged_regions[-1]
        )

        gap = (
            y1
            - previous[1]
        )

        if gap <= int(
            median_height * 0.65
        ):

            previous[1] = y2

        else:

            merged_regions.append(
                [y1, y2]
            )

    line_images = []

    for y1, y2 in merged_regions:

        line_height = y2 - y1

        if line_height < 8:
            continue

        padding_y = max(
            15,
            int(line_height * 0.65),
        )

        crop_y1 = max(
            0,
            y1 - padding_y,
        )

        crop_y2 = min(
            height,
            y2 + padding_y,
        )

        crop = rgb[
            crop_y1:crop_y2,
            0:width,
        ]

        if crop.size == 0:
            continue

        crop_gray = cv2.cvtColor(
            crop,
            cv2.COLOR_RGB2GRAY,
        )

        crop_binary = cv2.adaptiveThreshold(
            crop_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            11,
        )

        cols = np.sum(
            crop_binary > 0,
            axis=0,
        )

        col_threshold = max(
            2,
            int(crop.shape[0] * 0.025),
        )

        active_cols = (
            cols >= col_threshold
        )

        active_indices = np.where(
            active_cols
        )[0]

        if len(active_indices) > 0:

            x1 = max(
                0,
                int(
                    active_indices[0]
                ) - 20,
            )

            x2 = min(
                width,
                int(
                    active_indices[-1]
                ) + 20,
            )

            crop = crop[
                :,
                x1:x2,
            ]

        if crop.shape[1] < 80:
            continue

        if crop.shape[0] < 20:
            continue

        line_images.append(
            Image.fromarray(
                crop
            ).convert("RGB")
        )

    return line_images


# =====================================================================
# FALLBACK HANDWRITING SEGMENTATION
# =====================================================================

def create_fallback_handwriting_lines(
    image: Image.Image,
) -> List[Image.Image]:
    """Fallback handwriting line detection using PIL (no OpenCV)."""
    
    # Convert to numpy array for processing
    rgb = np.array(
        image.convert("RGB")
    )
    
    height, width, _ = rgb.shape
    
    # Simple threshold using PIL if cv2 not available
    if not HAS_CV2:
        # Convert to grayscale using PIL
        gray_img = image.convert("L")
        gray = np.array(gray_img)
        
        # Simple Otsu-like threshold
        threshold_value = np.mean(gray) + np.std(gray)
        binary = (gray < threshold_value).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY,
        )

        binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV
            + cv2.THRESH_OTSU,
        )[1]

    row_pixels = np.sum(
        binary > 0,
        axis=1,
    )

    threshold = max(
        5,
        int(width * 0.004),
    )

    active = (
        row_pixels >= threshold
    )

    regions = []

    start = None

    for y, flag in enumerate(
        active
    ):

        if flag and start is None:

            start = y

        elif (
            not flag
            and start is not None
        ):

            end = y

            if end - start >= 10:

                regions.append(
                    (
                        start,
                        end,
                    )
                )

            start = None

    if start is not None:

        regions.append(
            (
                start,
                height,
            )
        )

    lines = []

    for y1, y2 in regions:

        pad = max(
            20,
            int(
                (y2 - y1)
                * 0.8
            ),
        )

        y1 = max(
            0,
            y1 - pad,
        )

        y2 = min(
            height,
            y2 + pad,
        )

        crop = rgb[
            y1:y2,
            :,
        ]

        if crop.shape[0] >= 20:

            lines.append(
                Image.fromarray(
                    crop
                ).convert("RGB")
            )

    return lines


# =====================================================================
# PREPARE TrOCR LINE
# =====================================================================

def prepare_trocr_line(
    image: Image.Image,
) -> Image.Image:

    image = image.convert(
        "RGB"
    )

    width, height = image.size

    pad_x = max(
        15,
        int(width * 0.03),
    )

    pad_y = max(
        10,
        int(height * 0.15),
    )

    canvas = Image.new(
        "RGB",
        (
            width + 2 * pad_x,
            height + 2 * pad_y,
        ),
        "white",
    )

    canvas.paste(
        image,
        (
            pad_x,
            pad_y,
        ),
    )

    return canvas


# =====================================================================
# LOAD FINE-TUNED HANDWRITING TrOCR
# =====================================================================

def load_handwriting_trocr():

    try:

        import torch

        from transformers import (
            TrOCRProcessor,
            VisionEncoderDecoderModel,
        )

    except ImportError as e:

        raise RuntimeError(
            "\nRequired packages are missing.\n\n"
            "Install with:\n"
            "pip install torch transformers sentencepiece"
        ) from e

    if (
        not FINE_TUNED_OCR_MODEL
        or FINE_TUNED_OCR_MODEL.startswith(
            "YOUR_HUGGINGFACE_"
        )
    ):

        raise RuntimeError(
            "\nNo Hugging Face TrOCR model has been configured.\n\n"
            "Set FINE_TUNED_OCR_MODEL to the repository ID "
            "of your fine-tuned TrOCR model.\n\n"
            "Example:\n"
            "FINE_TUNED_OCR_MODEL = "
            "\"username/prescription-trocr\"\n\n"
            "Do NOT use:\n"
            "\"Kashaf23/clinical-prescription-biobert\"\n"
            "because BioBERT is an NER model, not an OCR model."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "LOADING FINE-TUNED HANDWRITING TrOCR"
    )

    print(
        "=" * 70
    )

    print(
        f"\nHugging Face model:\n"
        f"{FINE_TUNED_OCR_MODEL}"
    )

    print(
        f"\nDevice: {device}"
    )

    # ---------------------------------------------------------------
    # Load processor directly from Hugging Face
    # ---------------------------------------------------------------

    print(
        "\nLoading TrOCR processor..."
    )

    processor = (
        TrOCRProcessor.from_pretrained(
            FINE_TUNED_OCR_MODEL,
            use_fast=False,
        )
    )

    print(
        "✓ Processor loaded"
    )

    # ---------------------------------------------------------------
    # Load model directly from Hugging Face
    # ---------------------------------------------------------------

    print(
        "\nLoading fine-tuned TrOCR model..."
    )

    model = (
        VisionEncoderDecoderModel.from_pretrained(
            FINE_TUNED_OCR_MODEL
        )
    )

    model = model.to(
        device
    )

    model.eval()

    print(
        "✓ Fine-tuned TrOCR loaded"
    )

    print(
        f"✓ Device: {device}"
    )

    print(
        f"✓ Hugging Face model: "
        f"{FINE_TUNED_OCR_MODEL}"
    )

    return (
        processor,
        model,
        device,
        "fine_tuned_trocr",
    )


# =====================================================================
# RUN TrOCR ON ONE LINE
# =====================================================================

def recognize_handwriting_line(
    line_image: Image.Image,
    processor,
    model,
    device,
) -> str:

    import torch

    prepared = prepare_trocr_line(
        line_image
    )

    pixel_values = processor(
        images=prepared,
        return_tensors="pt",
    ).pixel_values.to(
        device
    )

    with torch.no_grad():

        generated_ids = model.generate(
            pixel_values,
            num_beams=4,
            max_new_tokens=96,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
            length_penalty=1.0,
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    return normalize_ocr_text(
        text
    )


# =====================================================================
# REPETITION / GARBAGE
# =====================================================================

def repetition_ratio(
    text: str,
) -> float:

    words = [
        normalize_word(w)
        for w in text.split()
        if normalize_word(w)
    ]

    if len(words) < 4:
        return 0.0

    counts = {}

    for word in words:

        counts[word] = (
            counts.get(word, 0)
            + 1
        )

    repeated = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    return (
        repeated
        / len(words)
    )


def garbage_character_ratio(
    text: str,
) -> float:

    if not text:
        return 1.0

    allowed = 0

    total = 0

    for char in text:

        if char.isspace():
            continue

        total += 1

        if (
            char.isalpha()
            or char.isdigit()
        ):
            allowed += 1

    if total == 0:
        return 1.0

    return 1.0 - (
        allowed / total
    )


# =====================================================================
# LINE QUALITY
# =====================================================================

def handwriting_line_quality(
    text: str,
) -> float:

    if not text:
        return 0.0

    words = text.split()

    if not words:
        return 0.0

    normalized_words = [
        normalize_word(w)
        for w in words
    ]

    useful = [
        w
        for w in normalized_words
        if len(w) >= 2
    ]

    useful_ratio = (
        len(useful)
        / len(normalized_words)
    )

    rep = repetition_ratio(
        text
    )

    garbage = garbage_character_ratio(
        text
    )

    score = (
        0.65 * useful_ratio
        + 0.20 * (1.0 - rep)
        + 0.15 * (1.0 - garbage)
    )

    return max(
        0.0,
        min(score, 1.0),
    )


# =====================================================================
# HANDWRITING CLEANUP
# =====================================================================

def clean_handwriting_text(
    text: str,
) -> str:

    if not text:
        return ""

    lines = []

    for raw_line in text.splitlines():

        line = raw_line.strip()

        if not line:
            continue

        if re.fullmatch(
            r"(.)\1{3,}",
            line,
        ):
            continue

        words = line.split()

        if len(words) >= 5:

            normalized = [
                normalize_word(w)
                for w in words
            ]

            if normalized:

                counts = {}

                for word in normalized:

                    counts[word] = (
                        counts.get(word, 0)
                        + 1
                    )

                most_common = max(
                    counts.values()
                )

                if (
                    most_common
                    / len(normalized)
                    > 0.70
                ):
                    continue

        lines.append(
            line
        )

    return normalize_ocr_text(
        "\n".join(lines)
    )


# =====================================================================
# HALLUCINATION FILTER
# =====================================================================

HALLUCINATION_PHRASES = [

    "what links here",
    "related changes",
    "upload file",
    "special pages",
    "permanent link",
    "page information",
    "cite this page",
    "controlled ward",
    "warning one",
    "company warning",
    "web:",
    "email:",
    "www.",
    "http://",
    "https://",
    "broadcast",
]


def hallucination_score(
    text: str,
) -> float:

    if not text:
        return 1.0

    normalized = text.lower()

    score = 0.0

    phrase_hits = sum(
        1
        for phrase in HALLUCINATION_PHRASES
        if phrase in normalized
    )

    if phrase_hits:

        score += min(
            0.60,
            phrase_hits * 0.20,
        )

    rep = repetition_ratio(
        text
    )

    if rep > 0.60:
        score += 0.35

    elif rep > 0.40:
        score += 0.25

    elif rep > 0.25:
        score += 0.12

    if re.search(
        r"(.)\1{4,}",
        normalized,
    ):
        score += 0.25

    words = normalized.split()

    if words:

        long_tokens = sum(
            1
            for word in words
            if len(
                normalize_word(word)
            ) > 30
        )

        if long_tokens >= 2:
            score += 0.30

        elif long_tokens == 1:
            score += 0.15

    return max(
        0.0,
        min(score, 1.0),
    )


# =====================================================================
# PRESCRIPTION CONTEXT
# =====================================================================

PRESCRIPTION_CONTEXT_WORDS = {

    "rx",

    "tab",
    "tablet",
    "tabs",

    "cap",
    "capsule",
    "caps",

    "syp",
    "syrup",

    "susp",
    "suspension",

    "inj",
    "injection",

    "cream",
    "ointment",

    "gel",

    "paste",

    "drops",
    "drop",

    "mg",
    "mcg",
    "ml",
    "iu",

    "bd",
    "bid",
    "tid",
    "qid",

    "od",
    "qd",

    "hs",
    "stat",

    "daily",
    "once",
    "twice",
    "thrice",

    "before",
    "after",

    "meal",
    "meals",

    "day",
    "days",

    "week",
    "weeks",

    "sig",
    "adv",
}


def prescription_context_score(
    text: str,
) -> float:

    words = [
        normalize_word(w)
        for w in text.split()
        if normalize_word(w)
    ]

    if not words:
        return 0.0

    context_hits = sum(
        1
        for word in words
        if word in PRESCRIPTION_CONTEXT_WORDS
    )

    dosage_hits = len(
        re.findall(
            r"\b\d+(?:\.\d+)?\s?"
            r"(?:mg|mcg|ml|g|iu)\b",
            text,
            re.IGNORECASE,
        )
    )

    score = (
        0.55 * min(
            context_hits / 3.0,
            1.0,
        )
        + 0.45 * min(
            dosage_hits / 2.0,
            1.0,
        )
    )

    return min(
        score,
        1.0,
    )


# =====================================================================
# HANDWRITING OUTPUT VALIDATION
# =====================================================================

def validate_handwriting_output(
    text: str,
) -> Tuple[bool, float, str]:

    if not text:

        return (
            False,
            0.0,
            "empty OCR output",
        )

    normalized = text.strip()

    words = normalized.split()

    if not words:

        return (
            False,
            0.0,
            "no words",
        )

    hallucination = (
        hallucination_score(
            normalized
        )
    )

    context = (
        prescription_context_score(
            normalized
        )
    )

    repetition = repetition_ratio(
        normalized
    )

    garbage = garbage_character_ratio(
        normalized
    )

    if hallucination >= 0.70:

        return (
            False,
            0.05,
            "strong hallucination pattern",
        )

    if repetition >= 0.70:

        return (
            False,
            0.05,
            "excessive token repetition",
        )

    word_score = min(
        len(words) / 8.0,
        1.0,
    )

    score = (
        0.30 * word_score
        + 0.30 * context
        + 0.25 * (
            1.0 - hallucination
        )
        + 0.15 * (
            1.0 - repetition
        )
    )

    if (
        score >= 0.30
        and garbage < 0.45
        and hallucination < 0.55
    ):

        return (
            True,
            score,
            "plausible handwriting OCR",
        )

    return (
        False,
        score,
        "insufficient evidence",
    )


# =====================================================================
# HANDWRITING LINE OCR
# =====================================================================

def run_handwriting_line_pipeline(
    image: Image.Image,
    processor,
    model,
    device,
) -> Tuple[str, List[str]]:

    print(
        "\nDetecting handwritten lines..."
    )

    lines = detect_handwriting_lines(
        image
    )

    print(
        f"✓ Detected "
        f"{len(lines)} handwriting regions"
    )

    if len(lines) < 2:

        print(
            "⚠ Too few handwriting regions."
        )

        print(
            "Trying fallback line segmentation..."
        )

        lines = (
            create_fallback_handwriting_lines(
                image
            )
        )

        print(
            f"✓ Fallback produced "
            f"{len(lines)} regions"
        )

    if len(lines) > 30:

        print(
            "⚠ Too many small regions detected."
        )

        print(
            "Using the first 30 regions."
        )

        lines = lines[:30]

    recognized_lines = []

    for index, line_image in enumerate(
        lines,
        start=1,
    ):

        print(
            f"\nRecognizing line "
            f"{index}/{len(lines)}..."
        )

        try:

            text = recognize_handwriting_line(
                line_image,
                processor,
                model,
                device,
            )

        except Exception as e:

            print(
                f"⚠ Line {index} failed:"
            )

            print(
                repr(e)
            )

            continue

        text = normalize_ocr_text(
            text
        )

        quality = (
            handwriting_line_quality(
                text
            )
        )

        print(
            f"  OCR: {text}"
        )

        print(
            f"  Line quality: "
            f"{quality:.3f}"
        )

        if text and quality >= 0.20:

            recognized_lines.append(
                text
            )

    combined = "\n".join(
        recognized_lines
    )

    combined = clean_handwriting_text(
        combined
    )

    return (
        combined,
        recognized_lines,
    )


# =====================================================================
# HANDWRITTEN PRESCRIPTION OCR
# =====================================================================

def extract_text_handwriting(
    image: Image.Image,
) -> OCRResult:

    start = time.perf_counter()

    print(
        "\n"
        + "=" * 70
    )

    print(
        "HANDWRITTEN PRESCRIPTION OCR"
    )

    print(
        "=" * 70
    )

    print(
        "\nHANDWRITING PIPELINE:"
    )

    print(
        "  Image"
    )

    print(
        "    ↓"
    )

    print(
        "  Line detection"
    )

    print(
        "    ↓"
    )

    print(
        "  Handwritten line crops"
    )

    print(
        "    ↓"
    )

    print(
        "  Fine-tuned prescription TrOCR"
    )

    print(
        "    ↓"
    )

    print(
        "  Text reconstruction"
    )

    print(
        "    ↓"
    )

    print(
        "  Conservative validation"
    )

    print(
        "\n✓ Printed Tesseract pipeline remains unchanged."
    )

    print(
        "✓ Fine-tuned TrOCR is the handwriting recognizer."
    )

    print(
        f"✓ OCR model: {FINE_TUNED_OCR_MODEL}"
    )

    # ---------------------------------------------------------------
    # IMAGE QUALITY
    # ---------------------------------------------------------------

    quality = assess_image_quality(
        image
    )

    print(
        "\nInput image:"
    )

    print(
        f"  Resolution: "
        f"{quality.width} x "
        f"{quality.height}"
    )

    print(
        f"  Blur score: "
        f"{quality.blur_score:.2f}"
    )

    print(
        f"  Brightness: "
        f"{quality.brightness:.2f}"
    )

    print(
        f"  Contrast: "
        f"{quality.contrast:.2f}"
    )

    print(
        f"  Quality score: "
        f"{quality.quality_score:.3f}"
    )

    # ---------------------------------------------------------------
    # PREPARE
    # ---------------------------------------------------------------

    print(
        "\nPreparing handwritten prescription..."
    )

    prepared = prepare_handwriting_image(
        image
    )

    print(
        f"Prepared image: "
        f"{prepared.width} x "
        f"{prepared.height}"
    )

    # ---------------------------------------------------------------
    # LOAD MODEL
    # ---------------------------------------------------------------

    try:

        (
            processor,
            model,
            device,
            model_name,
        ) = load_handwriting_trocr()

    except Exception as e:

        print(
            "\n✗ Could not initialize handwriting OCR."
        )

        print(
            repr(e)
        )

        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="prescription_handwriting",
            inference_time=(
                time.perf_counter()
                - start
            ),
            quality_score=0.0,
            preprocessing=(
                "fine-tuned handwriting model "
                "loading failed"
            ),
            reliability="failed",
        )

    # ---------------------------------------------------------------
    # RUN LINE OCR
    # ---------------------------------------------------------------

    try:

        final_text, recognized_lines = (
            run_handwriting_line_pipeline(
                prepared,
                processor,
                model,
                device,
            )
        )

    except Exception as e:

        print(
            "\n✗ Handwriting OCR failed:"
        )

        print(
            repr(e)
        )

        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="prescription_handwriting",
            inference_time=(
                time.perf_counter()
                - start
            ),
            quality_score=0.0,
            preprocessing=(
                "line-level fine-tuned "
                "TrOCR failed"
            ),
            reliability="failed",
        )

    # ---------------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "COMBINED HANDWRITING OCR"
    )

    print(
        "=" * 70
    )

    print(
        final_text
        if final_text
        else "[EMPTY]"
    )

    # ---------------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------------

    valid, evidence_score, reason = (
        validate_handwriting_output(
            final_text
        )
    )

    hallucination = (
        hallucination_score(
            final_text
        )
    )

    context = (
        prescription_context_score(
            final_text
        )
    )

    print(
        "\nHandwriting OCR analysis:"
    )

    print(
        f"  Model: {model_name}"
    )

    print(
        f"  Hugging Face model: "
        f"{FINE_TUNED_OCR_MODEL}"
    )

    print(
        f"  Recognized lines: "
        f"{len(recognized_lines)}"
    )

    print(
        f"  Evidence score: "
        f"{evidence_score:.3f}"
    )

    print(
        f"  Prescription context: "
        f"{context:.3f}"
    )

    print(
        f"  Hallucination score: "
        f"{hallucination:.3f}"
    )

    print(
        f"  Validation: "
        f"{reason}"
    )

    if not valid:

        print(
            "\n⚠ OCR output did not pass reliability filtering."
        )

        print(
            "⚠ No clinical entities will be inferred."
        )

        return OCRResult(
            text="",
            mean_confidence=0.0,
            n_words=0,
            engine="prescription_handwriting",
            inference_time=(
                time.perf_counter()
                - start
            ),
            quality_score=evidence_score,
            preprocessing=(
                "line segmentation + "
                "fine-tuned handwritten TrOCR + "
                "conservative filtering"
            ),
            reliability="very_low",
        )

    # ---------------------------------------------------------------
    # FINAL QUALITY
    # ---------------------------------------------------------------

    final_hallucination = (
        hallucination_score(
            final_text
        )
    )

    line_quality_scores = [
        handwriting_line_quality(
            line
        )
        for line in recognized_lines
    ]

    mean_line_quality = (
        float(
            np.mean(
                line_quality_scores
            )
        )
        if line_quality_scores
        else 0.0
    )

    final_quality = (
        0.40 * evidence_score
        + 0.35 * mean_line_quality
        + 0.25 * (
            1.0 - final_hallucination
        )
    )

    if final_quality >= 0.80:

        reliability = "high"

    elif final_quality >= 0.60:

        reliability = "moderate"

    elif final_quality >= 0.40:

        reliability = "low"

    else:

        reliability = "very_low"

    words = final_text.split()

    # ---------------------------------------------------------------
    # FINAL OUTPUT
    # ---------------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL HANDWRITING OCR"
    )

    print(
        "=" * 70
    )

    print(
        final_text
    )

    print(
        "-" * 70
    )

    print(
        f"Model: {model_name}"
    )

    print(
        f"Hugging Face model: "
        f"{FINE_TUNED_OCR_MODEL}"
    )

    print(
        f"Lines: {len(recognized_lines)}"
    )

    print(
        f"Final quality score: "
        f"{final_quality:.3f}"
    )

    print(
        f"Reliability: "
        f"{reliability}"
    )

    return OCRResult(
        text=final_text,
        mean_confidence=0.0,
        n_words=len(words),
        engine="prescription_handwriting",
        inference_time=(
            time.perf_counter()
            - start
        ),
        quality_score=final_quality,
        preprocessing=(
            "line segmentation + "
            "fine-tuned handwritten TrOCR + "
            "conservative filtering"
        ),
        psm=0,
        reliability=reliability,
    )


# =====================================================================
# OPTIONAL DONUT
# =====================================================================

def load_prescription_handwriting_model():

    try:

        import torch

        from transformers import (
            DonutProcessor,
            VisionEncoderDecoderModel,
        )

    except ImportError as e:

        raise RuntimeError(
            "\nRequired packages are missing.\n\n"
            "Install with:\n"
            "pip install torch transformers sentencepiece"
        ) from e

    print(
        "\n"
        + "=" * 70
    )

    print(
        "LOADING EXPERIMENTAL DONUT MODEL"
    )

    print(
        "=" * 70
    )

    print(
        f"\nModel:"
    )

    print(
        HANDWRITING_PRESCRIPTION_MODEL
    )

    processor = (
        DonutProcessor.from_pretrained(
            HANDWRITING_PRESCRIPTION_MODEL
        )
    )

    model = (
        VisionEncoderDecoderModel.from_pretrained(
            HANDWRITING_PRESCRIPTION_MODEL
        )
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = model.to(
        device
    )

    model.eval()

    print(
        f"✓ Device: {device}"
    )

    return (
        processor,
        model,
        device,
    )


def run_prescription_ocr(
    image: Image.Image,
    processor,
    model,
    device,
) -> str:

    import torch

    image = image.convert(
        "RGB"
    )

    pixel_values = processor(
        images=image,
        return_tensors="pt",
    ).pixel_values.to(
        device
    )

    task_prompt = "<s_ocr>"

    decoder_input_ids = (
        processor.tokenizer(
            task_prompt,
            return_tensors="pt",
        ).input_ids.to(
            device
        )
    )

    with torch.no_grad():

        generated_ids = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=512,
            num_beams=1,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    text = text.replace(
        "<s_ocr>",
        "",
    )

    return normalize_ocr_text(
        text
    )


# =====================================================================
# OPTIONAL MEDICAL TrOCR
# =====================================================================

def load_medical_trocr():

    try:

        from transformers import (
            TrOCRProcessor,
            VisionEncoderDecoderModel,
        )

    except ImportError as e:

        raise ImportError(
            "Install transformers first:\n"
            "pip install transformers torch sentencepiece"
        ) from e

    print(
        "\nLoading Medical TrOCR..."
    )

    print(
        f"Model: {MEDICAL_TROCR_MODEL}"
    )

    processor = (
        TrOCRProcessor.from_pretrained(
            MEDICAL_TROCR_MODEL,
            use_fast=False,
        )
    )

    model = (
        VisionEncoderDecoderModel.from_pretrained(
            MEDICAL_TROCR_MODEL
        )
    )

    return (
        processor,
        model,
    )


def extract_text_trocr(
    image: Image.Image,
    processor,
    model,
) -> OCRResult:

    import torch

    start = time.perf_counter()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = model.to(
        device
    )

    model.eval()

    processed = image.convert(
        "RGB"
    )

    pixel_values = processor(
        images=processed,
        return_tensors="pt",
    ).pixel_values.to(
        device
    )

    with torch.no_grad():

        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=128,
            num_beams=4,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    text = normalize_ocr_text(
        text
    )

    words = text.split()

    return OCRResult(
        text=text,
        mean_confidence=0.0,
        n_words=len(words),
        engine="medical_trocr_experimental",
        inference_time=(
            time.perf_counter()
            - start
        ),
        quality_score=0.0,
        preprocessing="none",
        reliability="UNVERIFIED",
    )


# =====================================================================
# GROUNDED NER
# =====================================================================

def run_grounded_ner(
    ocr_result: OCRResult,
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PHASE 2: GROUNDED CLINICAL NER"
    )

    print(
        "=" * 70
    )

    if not ocr_result.text:

        print(
            "\n⚠ No OCR text available."
        )

        print(
            "⚠ NER skipped."
        )

        return []

    if extract_grounded_entities is None:

        print(
            "\n⚠ src.ner_highlighter could not be imported."
        )

        print(
            "⚠ NER skipped."
        )

        return []

    print(
        "\n✓ Running grounded clinical NER..."
    )

    entities = (
        extract_grounded_entities(
            ocr_result.text
        )
    )

    print(
        f"\n✓ Extracted entities: "
        f"{len(entities)}"
    )

    if highlight_terminal is not None:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "GROUNDED NER HIGHLIGHTED OCR"
        )

        print()

        print(
            highlight_terminal(
                ocr_result.text,
                entities,
            )
        )

    return entities


# =====================================================================
# MEDICATION VALIDATION
# =====================================================================

def run_medication_validation(
    ocr_result: OCRResult,
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PHASE 3: MEDICATION EVIDENCE VALIDATION"
    )

    print(
        "=" * 70
    )

    if not ocr_result.text:

        print(
            "\n⚠ No OCR text available."
        )

        return []

    try:

        from src.medication_validator import (
            validate_ocr_text,
            print_validated_medications,
        )

    except ImportError as e:

        print(
            "\n⚠ Medication validator could not be imported."
        )

        print(
            repr(e)
        )

        return []

    try:

        validation_results = (
            validate_ocr_text(
                ocr_result.text
            )
        )

        print_validated_medications(
            validation_results
        )

        return validation_results

    except Exception as e:

        print(
            "\n⚠ Medication validation failed."
        )

        print(
            repr(e)
        )

        return []


# =====================================================================
# MAIN OCR INTERFACE
# =====================================================================

def extract_text(
    image: Image.Image,
    engine: str = "tesseract",
) -> OCRResult:

    engine = engine.lower().strip()

    # ===============================================================
    # PRINTED
    # ===============================================================

    if engine == "tesseract":

        return safe_ocr(
            image
        )

    # ===============================================================
    # HANDWRITING
    # ===============================================================

    if engine in (
        "handwriting",
        "handwritten",
        "htr",
    ):

        return extract_text_handwriting(
            image
        )

    # ===============================================================
    # MEDICAL TROCR
    # ===============================================================

    if engine == "trocr":

        print(
            "\n"
            + "=" * 70
        )

        print(
            "MEDICAL TrOCR"
        )

        print(
            "=" * 70
        )

        processor, model = (
            load_medical_trocr()
        )

        return extract_text_trocr(
            image,
            processor,
            model,
        )

    # ===============================================================
    # HYBRID
    # ===============================================================

    if engine == "hybrid":

        print(
            "\nRunning Tesseract OCR..."
        )

        tesseract_result = safe_ocr(
            image
        )

        print(
            "\nRunning handwriting OCR..."
        )

        try:

            handwriting_result = (
                extract_text_handwriting(
                    image
                )
            )

            if (
                handwriting_result.text
                and handwriting_result.quality_score
                >= tesseract_result.quality_score
            ):

                print(
                    "\n✓ Handwriting OCR selected."
                )

                return handwriting_result

            print(
                "\n✓ Tesseract result retained."
            )

            return tesseract_result

        except Exception as e:

            print(
                "\n⚠ Handwriting OCR unavailable:"
            )

            print(
                repr(e)
            )

            return tesseract_result

    raise ValueError(

        f"Unknown OCR engine: {engine}\n\n"

        "Available engines:\n"
        "  tesseract\n"
        "  handwriting\n"
        "  trocr\n"
        "  hybrid"
    )


# =====================================================================
# FILE OCR
# =====================================================================

def extract_text_from_path(
    image_path: str,
    engine: str = "tesseract",
) -> OCRResult:

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )

    try:

        image = Image.open(
            image_path
        )

        image.load()

    except Exception as e:

        raise ValueError(
            f"Could not open image:\n"
            f"{image_path}\n"
            f"{e}"
        ) from e

    return extract_text(
        image,
        engine=engine,
    )


# =====================================================================
# RESULT DISPLAY
# =====================================================================

def print_result(
    result: OCRResult,
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CLINICAL PRESCRIPTION OCR RESULT"
    )

    print(
        "=" * 70
    )

    print(
        "\nEngine:"
    )

    print(
        f"  {result.engine}"
    )

    print(
        "\nPreprocessing:"
    )

    print(
        f"  {result.preprocessing}"
    )

    print(
        "\nInference time:"
    )

    print(
        f"  {result.inference_time:.3f} seconds"
    )

    print(
        "\nWords detected:"
    )

    print(
        f"  {result.n_words}"
    )

    if result.mean_confidence > 0:

        print(
            "\nMean Tesseract confidence:"
        )

        print(
            f"  {result.mean_confidence:.1f}%"
        )

    else:

        print(
            "\nMean confidence:"
        )

        print(
            "  N/A for neural handwriting OCR"
        )

    print(
        "\nOCR reliability:"
    )

    print(
        f"  {result.reliability}"
    )

    print(
        "\nInternal quality score:"
    )

    print(
        f"  {result.quality_score:.3f}"
    )

    print(
        "\nExtracted text:"
    )

    print(
        "-" * 70
    )

    if result.text:

        print(
            result.text
        )

    else:

        print(
            "[NO RELIABLE TEXT EXTRACTED]"
        )

    print(
        "=" * 70
    )


# =====================================================================
# COMPLETE PIPELINE
# =====================================================================

def run_complete_pipeline(
    image: Image.Image,
    engine: str = "handwriting",
):

    # ===============================================================
    # PHASE 1
    # ===============================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PHASE 1: OCR"
    )

    print(
        "=" * 70
    )

    result = extract_text(
        image,
        engine=engine,
    )

    print_result(
        result
    )

    # ===============================================================
    # PHASE 2
    # ===============================================================

    entities = run_grounded_ner(
        result
    )

    # ===============================================================
    # PHASE 3
    # ===============================================================

    validation_results = (
        run_medication_validation(
            result
        )
    )

    # ===============================================================
    # COMPLETE
    # ===============================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "OCR + GROUNDED NER + "
        "MEDICATION VALIDATION COMPLETE"
    )

    print(
        "=" * 70
    )

    return {
        "ocr_result": result,
        "entities": entities,
        "medication_validation": (
            validation_results
        ),
    }


# =====================================================================
# CLI
# =====================================================================

if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            '  python -m src.ocr "image.jpg"'
        )

        print(
            '  python -m src.ocr "image.jpg" handwriting'
        )

        print(
            '  python -m src.ocr "image.jpg" tesseract'
        )

        print(
            '  python -m src.ocr "image.jpg" hybrid'
        )

        print(
            '  python -m src.ocr "image.jpg" trocr'
        )

        sys.exit(1)

    image_path = sys.argv[1]

    engine = (
        sys.argv[2]
        if len(sys.argv) >= 3
        else "handwriting"
    )

    try:

        image_path_obj = Path(
            image_path
        )

        if not image_path_obj.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path_obj}"
            )

        image = Image.open(
            image_path_obj
        )

        image.load()

        run_complete_pipeline(
            image,
            engine=engine,
        )

    except Exception as e:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "OCR ERROR"
        )

        print(
            "=" * 70
        )

        print(
            repr(e)
        )

        raise