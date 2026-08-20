"""
Medication Evidence Validator
=============================

Validates medication candidates extracted from OCR.

The system NEVER invents a medication name.

It uses:
    1. Exact RxNorm match
    2. Normalized RxNorm match
    3. Approximate RxNorm match
    4. Local string similarity
    5. OCR evidence

Important:
    Approximate matching is treated as a candidate suggestion,
    NOT automatically as a correct medication.

A medication is only marked VALIDATED when sufficient evidence
exists.

RxNorm:
    National Library of Medicine RxNorm API
"""

from dataclasses import dataclass, asdict
from typing import Optional, List
import re
import requests
from difflib import SequenceMatcher


# =====================================================================
# CONFIGURATION
# =====================================================================

RXNORM_BASE_URL = (
    "https://rxnav.nlm.nih.gov/REST"
)

REQUEST_TIMEOUT = 8

# Minimum similarity for an approximate candidate.
# Keep this conservative to reduce hallucinated corrections.
MIN_SIMILARITY = 0.80

# Very high threshold for automatic validation.
HIGH_SIMILARITY = 0.92


# =====================================================================
# RESULT
# =====================================================================

@dataclass
class MedicationEvidence:

    ocr_text: str

    normalized_ocr: str

    matched_name: Optional[str]

    rxcui: Optional[str]

    match_type: str

    similarity: float

    validated: bool

    evidence: str


# =====================================================================
# NORMALIZATION
# =====================================================================

def normalize_medication_name(
    text: str,
) -> str:

    """
    Normalize OCR medication text.

    Example:

        "Paracatame!"
            ->
        "paracatame"

    This does NOT correct spelling.
    """

    if not text:
        return ""

    text = text.lower()

    # Remove dosage information.

    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*"
        r"(?:mg|mcg|g|ml|iu|units?)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove common prescription formatting.

    text = re.sub(
        r"\b(tab|tablet|cap|capsule|syrup|"
        r"injection|inj|oral|po)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Keep letters and spaces.

    text = re.sub(
        r"[^a-zA-Z\s]",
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
# STRING SIMILARITY
# =====================================================================

def similarity(
    a: str,
    b: str,
) -> float:

    a = normalize_medication_name(a)
    b = normalize_medication_name(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(
        None,
        a,
        b,
    ).ratio()


# =====================================================================
# RXNORM REQUEST
# =====================================================================

def rxnorm_request(
    endpoint: str,
    params: dict,
) -> Optional[dict]:

    """
    Safely call RxNorm.

    Returns None if the online service is unavailable.
    """

    url = (
        RXNORM_BASE_URL
        + endpoint
    )

    try:

        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        print(
            f"\nWARNING: RxNorm request failed: {e}"
        )

        return None


# =====================================================================
# EXACT / NORMALIZED SEARCH
# =====================================================================

def find_rxnorm_exact(
    medication: str,
    search_mode: int,
) -> Optional[str]:

    """
    RxNorm string search.

    search_mode:

        0 = exact
        1 = normalized
        2 = exact or normalized
    """

    data = rxnorm_request(
        "/rxcui.json",
        {
            "name": medication,
            "search": search_mode,
            "allsrc": 0,
        },
    )

    if not data:
        return None

    id_group = data.get(
        "idGroup",
        {},
    )

    ids = id_group.get(
        "rxnormId",
        [],
    )

    if isinstance(ids, str):
        ids = [ids]

    if not ids:
        return None

    return ids[0]


# =====================================================================
# RXNORM APPROXIMATE SEARCH
# =====================================================================

def find_rxnorm_approximate(
    medication: str,
) -> Optional[dict]:

    """
    Approximate RxNorm search.

    Returns the first candidate.

    IMPORTANT:
        RxNorm itself warns that approximate-match scores do not
        have an absolute meaning, therefore we calculate our own
        similarity after retrieving the candidate.
    """

    data = rxnorm_request(
        "/Prescribe/approximateTerm.json",
        {
            "term": medication,
            "maxEntries": 5,
            "option": 1,
        },
    )

    if not data:
        return None

    candidates = (
        data
        .get("approximateGroup", {})
        .get("candidate", [])
    )

    if isinstance(
        candidates,
        dict,
    ):
        candidates = [candidates]

    if not candidates:
        return None

    best = None

    best_similarity = 0.0

    for candidate in candidates:

        candidate_name = (
            candidate.get("name")
            or candidate.get("conceptName")
            or ""
        )

        if not candidate_name:
            continue

        score = similarity(
            medication,
            candidate_name,
        )

        if score > best_similarity:

            best_similarity = score

            best = {
                "rxcui": candidate.get(
                    "rxcui"
                ),
                "name": candidate_name,
                "similarity": score,
            }

    return best


# =====================================================================
# VALIDATE ONE MEDICATION
# =====================================================================

def validate_medication(
    medication: str,
) -> MedicationEvidence:

    """
    Validate a medication candidate.

    Validation hierarchy:

        1. Exact
        2. Normalized
        3. Approximate + similarity
        4. Reject / uncertain

    We NEVER automatically replace a medication merely because
    an approximate result exists.
    """

    original = medication.strip()

    normalized = normalize_medication_name(
        original
    )

    if not normalized:

        return MedicationEvidence(
            ocr_text=original,
            normalized_ocr=normalized,
            matched_name=None,
            rxcui=None,
            match_type="invalid",
            similarity=0.0,
            validated=False,
            evidence="Empty medication candidate.",
        )

    # ---------------------------------------------------------------
    # EXACT
    # ---------------------------------------------------------------

    rxcui = find_rxnorm_exact(
        normalized,
        0,
    )

    if rxcui:

        return MedicationEvidence(
            ocr_text=original,
            normalized_ocr=normalized,
            matched_name=normalized,
            rxcui=rxcui,
            match_type="exact",
            similarity=1.0,
            validated=True,
            evidence=(
                "Exact RxNorm medication match."
            ),
        )

    # ---------------------------------------------------------------
    # NORMALIZED
    # ---------------------------------------------------------------

    rxcui = find_rxnorm_exact(
        normalized,
        1,
    )

    if rxcui:

        return MedicationEvidence(
            ocr_text=original,
            normalized_ocr=normalized,
            matched_name=normalized,
            rxcui=rxcui,
            match_type="normalized",
            similarity=1.0,
            validated=True,
            evidence=(
                "Normalized RxNorm medication match."
            ),
        )

    # ---------------------------------------------------------------
    # APPROXIMATE
    # ---------------------------------------------------------------

    candidate = find_rxnorm_approximate(
        normalized
    )

    if candidate:

        candidate_name = candidate[
            "name"
        ]

        score = candidate[
            "similarity"
        ]

        # -----------------------------------------------------------
        # Very strong approximate match
        # -----------------------------------------------------------

        if score >= HIGH_SIMILARITY:

            return MedicationEvidence(
                ocr_text=original,
                normalized_ocr=normalized,
                matched_name=candidate_name,
                rxcui=candidate.get(
                    "rxcui"
                ),
                match_type="approximate_high",
                similarity=score,
                validated=True,
                evidence=(
                    "Strong OCR-to-RxNorm "
                    "approximate match."
                ),
            )

        # -----------------------------------------------------------
        # Medium similarity
        # -----------------------------------------------------------

        if score >= MIN_SIMILARITY:

            return MedicationEvidence(
                ocr_text=original,
                normalized_ocr=normalized,
                matched_name=candidate_name,
                rxcui=candidate.get(
                    "rxcui"
                ),
                match_type="approximate_uncertain",
                similarity=score,
                validated=False,
                evidence=(
                    "Possible medication match, "
                    "but evidence is insufficient "
                    "for automatic correction."
                ),
            )

    # ---------------------------------------------------------------
    # NO MATCH
    # ---------------------------------------------------------------

    return MedicationEvidence(
        ocr_text=original,
        normalized_ocr=normalized,
        matched_name=None,
        rxcui=None,
        match_type="no_match",
        similarity=0.0,
        validated=False,
        evidence=(
            "No sufficiently reliable RxNorm "
            "match was found."
        ),
    )


# =====================================================================
# EXTRACT MEDICATION-LIKE CANDIDATES
# =====================================================================

def extract_medication_candidates(
    text: str,
) -> List[str]:

    """
    Extract candidate strings from OCR text.

    This function intentionally does NOT decide that something
    is definitely a medication.

    It looks for prescription-like lines.

    Example:

        "Paracetamol 500mg 1 tab twice daily"

    Candidate:

        "Paracetamol"
    """

    candidates = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # -----------------------------------------------------------
        # Lines containing dosage are particularly useful.
        # -----------------------------------------------------------

        if not re.search(
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:mg|mcg|g|ml|iu|units?)\b",
            line,
            flags=re.IGNORECASE,
        ):
            continue

        # -----------------------------------------------------------
        # Remove obvious prescription instructions.
        # -----------------------------------------------------------

        candidate = re.sub(
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:mg|mcg|g|ml|iu|units?)\b.*$",
            "",
            line,
            flags=re.IGNORECASE,
        )

        candidate = re.sub(
            r"^[\-\+\*\•\|\s]+",
            "",
            candidate,
        )

        candidate = normalize_medication_name(
            candidate
        )

        if not candidate:
            continue

        # Avoid huge sentences.

        if len(candidate.split()) > 4:
            continue

        candidates.append(
            candidate
        )

    # Remove duplicates while preserving order.

    unique = []

    seen = set()

    for candidate in candidates:

        key = candidate.lower()

        if key not in seen:

            seen.add(key)

            unique.append(
                candidate
            )

    return unique


# =====================================================================
# VALIDATE OCR DOCUMENT
# =====================================================================

def validate_ocr_text(
    text: str,
) -> List[MedicationEvidence]:

    """
    Validate all medication-like candidates found in OCR text.
    """

    candidates = (
        extract_medication_candidates(
            text
        )
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MEDICATION EVIDENCE VALIDATION"
    )

    print(
        "=" * 70
    )

    print(
        f"\nCandidates found: "
        f"{len(candidates)}"
    )

    if not candidates:

        print(
            "\nNo medication-like candidates found."
        )

        return []

    results = []

    for candidate in candidates:

        print(
            f"\nChecking: {candidate}"
        )

        result = validate_medication(
            candidate
        )

        results.append(
            result
        )

        if result.validated:

            print(
                f"  ✓ VALIDATED"
            )

            print(
                f"  Medication: "
                f"{result.matched_name}"
            )

            print(
                f"  RxCUI: "
                f"{result.rxcui}"
            )

            print(
                f"  Match: "
                f"{result.match_type}"
            )

            print(
                f"  Similarity: "
                f"{result.similarity:.3f}"
            )

        elif result.match_type == (
            "approximate_uncertain"
        ):

            print(
                "  ? UNCERTAIN"
            )

            print(
                f"  Possible match: "
                f"{result.matched_name}"
            )

            print(
                f"  Similarity: "
                f"{result.similarity:.3f}"
            )

            print(
                "  NOT automatically corrected."
            )

        else:

            print(
                "  ✗ NOT VALIDATED"
            )

    return results


# =====================================================================
# DISPLAY SAFE RESULTS
# =====================================================================

def print_validated_medications(
    results: List[MedicationEvidence],
):

    print(
        "\n" + "=" * 70
    )

    print(
        "VALIDATED MEDICATIONS"
    )

    print(
        "=" * 70
    )

    validated = [
        result
        for result in results
        if result.validated
    ]

    if not validated:

        print(
            "\nNo medications were validated."
        )

        return

    for result in validated:

        print(
            f"\n✓ {result.matched_name}"
        )

        print(
            f"  OCR: {result.ocr_text}"
        )

        print(
            f"  RxCUI: {result.rxcui}"
        )

        print(
            f"  Evidence: {result.evidence}"
        )


# =====================================================================
# CLI TEST
# =====================================================================

if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python -m src.medication_validator "
            "\"OCR text\""
        )

        sys.exit(1)

    text = sys.argv[1]

    results = validate_ocr_text(
        text
    )

    print_validated_medications(
        results
    )