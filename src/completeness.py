"""
Completeness checker for the clinical prescription extraction pipeline.

Purpose:
    - Report which information was explicitly detected.
    - Flag information that was not detected.
    - NEVER infer, estimate, or invent missing clinical information.

Entity types:
    MEDICATION
    DOSAGE
    FREQUENCY
    DURATION
    SYMPTOM

Safety boundary:
    This module performs information organization only.
    Missing information is reported as missing; it is never guessed.
"""

from dataclasses import dataclass
from typing import Dict, List

from src.ner_rule_based import Entity


# ============================================================
# CONFIGURATION
# ============================================================

# These are the prescription fields that the system checks for
# completeness.
#
# They are NOT medical requirements or recommendations.
REQUIRED_FIELDS = [
    "MEDICATION",
    "DOSAGE",
    "FREQUENCY",
    "DURATION",
]

# SYMPTOM is extracted and displayed, but is not considered a
# missing prescription field.
OPTIONAL_FIELDS = [
    "SYMPTOM",
]


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class CompletenessReport:
    """
    Stores the result of completeness checking.

    present:
        Dictionary containing explicitly extracted values.

    missing:
        Fields from REQUIRED_FIELDS that were not detected.

    is_complete:
        True only when all REQUIRED_FIELDS were detected.
    """

    present: Dict[str, List[str]]
    missing: List[str]
    is_complete: bool


# ============================================================
# HELPER
# ============================================================

def _unique_preserve_order(values: List[str]) -> List[str]:
    """
    Remove duplicate values while preserving their original order.

    Example:
        ["500 mg", "500 mg", "250 mg"]

    becomes:
        ["500 mg", "250 mg"]
    """

    seen = set()
    result = []

    for value in values:

        normalized = value.strip()

        if not normalized:
            continue

        key = normalized.lower()

        if key not in seen:
            seen.add(key)
            result.append(normalized)

    return result


# ============================================================
# COMPLETENESS CHECK
# ============================================================

def check_completeness(
    entities: List[Entity],
) -> CompletenessReport:
    """
    Check which prescription information was explicitly extracted.

    IMPORTANT:
    This function does NOT infer missing information.

    Example:

        Amoxicillin 500 mg TID

    produces:

        MEDICATION -> Amoxicillin
        DOSAGE     -> 500 mg
        FREQUENCY  -> TID
        DURATION   -> missing

    The function does NOT attempt to guess the duration.
    """

    # --------------------------------------------------------
    # Initialize all fields
    # --------------------------------------------------------

    all_fields = REQUIRED_FIELDS + OPTIONAL_FIELDS

    present: Dict[str, List[str]] = {
        field: []
        for field in all_fields
    }

    # --------------------------------------------------------
    # Collect explicitly extracted entities
    # --------------------------------------------------------

    for entity in entities:

        if entity.label in present:

            present[entity.label].append(
                entity.text.strip()
            )

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    for field in present:

        present[field] = _unique_preserve_order(
            present[field]
        )

    # --------------------------------------------------------
    # Determine missing required fields
    # --------------------------------------------------------

    missing = [
        field
        for field in REQUIRED_FIELDS
        if not present[field]
    ]

    # --------------------------------------------------------
    # Return report
    # --------------------------------------------------------

    return CompletenessReport(
        present=present,
        missing=missing,
        is_complete=(len(missing) == 0),
    )


# ============================================================
# FORMATTED REPORT
# ============================================================

def format_report(
    report: CompletenessReport,
) -> str:
    """
    Convert CompletenessReport into a human-readable report.
    """

    lines = []

    lines.append("Prescription Information")
    lines.append("-" * 32)

    # --------------------------------------------------------
    # Required fields
    # --------------------------------------------------------

    for field in REQUIRED_FIELDS:

        values = report.present[field]

        if values:

            lines.append(
                f"{field}: "
                f"{', '.join(values)} ✓"
            )

        else:

            lines.append(
                f"{field}: "
                f"Not detected ⚠"
            )

    # --------------------------------------------------------
    # Symptoms
    # --------------------------------------------------------

    symptoms = report.present["SYMPTOM"]

    lines.append("")

    if symptoms:

        lines.append(
            f"SYMPTOM: {', '.join(symptoms)}"
        )

    else:

        lines.append(
            "SYMPTOM: None detected"
        )

    # --------------------------------------------------------
    # Completeness status
    # --------------------------------------------------------

    lines.append("")

    if report.is_complete:

        lines.append(
            "Status: All tracked prescription fields "
            "were detected."
        )

    else:

        lines.append(
            "Status: Some prescription information "
            "was not detected."
        )

        lines.append(
            "Missing: "
            + ", ".join(report.missing)
        )

    # --------------------------------------------------------
    # Safety notice
    # --------------------------------------------------------

    lines.append("")

    lines.append(
        "Note: 'Not detected' means the information was "
        "not found by the extraction system. It does not "
        "mean that the information is medically required, "
        "and no missing value has been inferred."
    )

    return "\n".join(lines)


# ============================================================
# SIMPLE PROGRAMMATIC HELPERS
# ============================================================

def has_field(
    report: CompletenessReport,
    field: str,
) -> bool:
    """
    Check whether a particular entity type was detected.
    """

    if field not in report.present:
        return False

    return bool(report.present[field])


def missing_fields(
    report: CompletenessReport,
) -> List[str]:
    """
    Return a copy of the missing required fields.
    """

    return list(report.missing)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from src.ner_rule_based import RuleBasedNER

    ner = RuleBasedNER()

    test_cases = [

        # ----------------------------------------------------
        # 1. Complete prescription
        # ----------------------------------------------------

        (
            "Amoxicillin 500 mg three times daily "
            "for 7 days."
        ),

        # ----------------------------------------------------
        # 2. Missing duration
        # ----------------------------------------------------

        (
            "Amoxicillin 500 mg twice daily."
        ),

        # ----------------------------------------------------
        # 3. Missing dosage
        # ----------------------------------------------------

        (
            "Amoxicillin TID for 7 days."
        ),

        # ----------------------------------------------------
        # 4. Missing frequency
        # ----------------------------------------------------

        (
            "Amoxicillin 500 mg for 7 days."
        ),

        # ----------------------------------------------------
        # 5. Missing dosage and duration
        # ----------------------------------------------------

        (
            "Amoxicillin TID."
        ),

        # ----------------------------------------------------
        # 6. Symptoms + medication
        # ----------------------------------------------------

        (
            "Patient has fever and headache. "
            "Start Amoxicillin 500 mg TID for 7 days."
        ),

        # ----------------------------------------------------
        # 7. Raw/incomplete input
        # ----------------------------------------------------

        (
            "Patient has fever. "
            "Take amoxicillin."
        ),
    ]

    for i, sample in enumerate(test_cases, 1):

        print("\n" + "=" * 65)
        print(f"TEST CASE {i}")
        print("=" * 65)

        print(f"\nInput:\n{sample}")

        entities = ner.extract_entities(sample)

        print("\nExtracted entities:")

        if entities:

            for entity in entities:

                print(
                    f"  {entity.label:12s} | "
                    f"{entity.text}"
                )

        else:

            print("  No entities detected.")

        report = check_completeness(entities)

        print("\n" + format_report(report))