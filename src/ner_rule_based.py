"""
Rule-based NER module for clinical prescription information extraction.

Baseline Model #1:
    Rule / Regex-based NER

Entity labels:
    MEDICATION
    DOSAGE
    FREQUENCY
    DURATION
    SYMPTOM

Designed for prescription-style clinical text.

Important safety behavior:
    "fever for 3 days"
        -> no treatment DURATION

    "chest pain for two days"
        -> no treatment DURATION

    "Amoxicillin 500 mg TID x 7 days"
        -> DURATION = "x 7 days"

The implementation is deliberately conservative:
    - medications come from drug_dictionary.txt
    - durations require a treatment anchor
    - symptom-duration constructions are rejected
    - no medication names are hallucinated
"""

import re

from dataclasses import dataclass
from pathlib import Path
from typing import List


# ============================================================
# PATHS
# ============================================================

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ============================================================
# ENTITY OBJECT
# ============================================================

@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int


# ============================================================
# COMMON WORDS
# ============================================================

NUMBER_WORDS = (
    r"(?:"
    r"one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|"
    r")"
)

NUMBER = rf"(?:\d+(?:\.\d+)?|{NUMBER_WORDS})"


# ============================================================
# DOSAGE
# ============================================================
#
# Supports:
#
#   500 mg
#   500mg
#   2.5 mg
#   875/125 mg
#   125 mcg
#   5 mL
#   100 IU
#   20 units
#   2 tablets
#   1 capsule
#   2 sprays
#
# ============================================================

DOSAGE_RE = re.compile(
    rf"""
    \b
    (?:
        # Combination dosage:
        # 875/125 mg
        \d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?
        \s*
        (?:mg|mcg|g|ml|l|units?|iu)
        |
        # Normal numeric dosage:
        # 500 mg, 2.5 mg, 10 mL
        \d+(?:\.\d+)?
        \s*
        (?:mg|mcg|g|ml|l|units?|iu)
        |
        # Tablet / capsule / spray quantities:
        # 1 tablet, two tablets, 2 sprays
        {NUMBER}
        \s+
        (?:tablets?|capsules?|pills?|sprays?|puffs?|drops?)
    )
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


# ============================================================
# FREQUENCY
# ============================================================
#
# Supports:
#
#   once daily
#   twice daily
#   three times a day
#   four times daily
#   daily
#   BID
#   TID
#   QID
#   q6h
#   q8h
#   q12h
#   PRN
#   every 6 hours
#   every 12 hours
#   every morning
#   every night
#   every evening
#   every morning and night
#   morning and night
#   morning and evening
#   at bedtime
#   before breakfast
#
# PO is intentionally NOT frequency.
#
# ============================================================

FREQUENCY_RE = re.compile(
    r"""
    (?:
        # once/twice/three times daily
        \b
        (?:once|twice|three\s+times|four\s+times|five\s+times)
        \s+
        (?:a\s+)?(?:day|daily)
        \b

        |

        # simple "daily"
        \bdaily\b

        |

        # every N hours
        \bevery\s+\d+\s+hours?\b

        |

        # every morning/night/evening
        \bevery\s+
        (?:morning|night|evening|afternoon|bedtime)
        \b

        |

        # q6h / q8h / q12h
        \bq\.?\d+\s*h\b

        |

        # BID / TID / QID
        \b(?:b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?)\b

        |

        # PRN
        \bprn\b

        |

        # every morning and night
        \bevery\s+
        (?:morning|evening|night)
        \s+and\s+
        (?:morning|evening|night)
        \b

        |

        # morning and night / morning and evening
        \b
        (?:morning|evening|night)
        \s+and\s+
        (?:morning|evening|night)
        \b

        |

        # at bedtime
        \bat\s+bedtime\b

        |

        # before breakfast / after breakfast
        \b
        (?:before|after)
        \s+(?:breakfast|lunch|dinner|meals?)
        \b

        |

        # once/twice in the morning/evening/night
        \b
        (?:once|twice)
        \s+(?:in\s+the\s+)?
        (?:morning|evening|night)
        \b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


# ============================================================
# DURATION
# ============================================================
#
# Supports:
#
#   for 7 days
#   for two weeks
#   x 7 days
#   x 2 weeks
#   7 days
#   7-day course
#   two-week course
#   for one week
#   10 to 14 days
#   10-14 days
#   days two through five
#
# Validation later decides whether the duration is actually
# a treatment duration.
#
# ============================================================

DURATION_RE = re.compile(
    rf"""
    (?:
        # ----------------------------------------------
        # for 7 days
        # for two weeks
        # for 10 to 14 days
        # ----------------------------------------------
        \bfor\s+
        (?:
            {NUMBER}
            (?:\s*(?:to|-)\s*{NUMBER})?
        )
        \s*
        (?:days?|weeks?|months?)
        \b

        |

        # ----------------------------------------------
        # x 7 days
        # x two weeks
        # ----------------------------------------------
        \bx\s+
        (?:
            {NUMBER}
            (?:\s*(?:to|-)\s*{NUMBER})?
        )
        \s*
        (?:days?|weeks?|months?)
        \b

        |

        # ----------------------------------------------
        # 7-day course
        # two-week course
        # 10-14 day course
        # ----------------------------------------------
        \b
        {NUMBER}
        (?:\s*(?:to|-)\s*{NUMBER})?
        \s*-
        \s*(?:day|week|month)
        \s+course
        \b

        |

        # ----------------------------------------------
        # standalone:
        # 7 days
        # 10 to 14 days
        # 10-14 days
        # ----------------------------------------------
        \b
        {NUMBER}
        (?:\s*(?:to|-)\s*{NUMBER})?
        \s*
        (?:days?|weeks?|months?)
        \b

        |

        # ----------------------------------------------
        # days two through five
        # days 2 through 5
        # ----------------------------------------------
        \bdays?\s+
        (?:{NUMBER})
        \s+through\s+
        (?:{NUMBER})
        \b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


# ============================================================
# SYMPTOMS
# ============================================================
#
# Conservative but broader clinical symptom/condition hints.
#
# We intentionally include common inflected forms such as
# "coughing".
#
# ============================================================

SYMPTOM_HINTS = re.compile(
    r"""
    \b(
        # Respiratory
        cough
        |coughing
        |congestion
        |wheezing
        |shortness\s+of\s+breath
        |dyspnea
        |hemoptysis
        |sore\s+throat
        |post[-\s]nasal\s+drip
        |bronchitis

        # Allergic / ENT
        |allergic\s+rhinitis
        |rhinitis
        |itching
        |rash

        # Pain
        |pain
        |chest\s+pain
        |abdominal\s+pain
        |stomach\s+ache
        |back\s+pain
        |joint\s+pain
        |muscle\s+pain

        # General
        |fever
        |nausea
        |vomiting
        |headache
        |dizziness
        |fatigue
        |chills
        |swelling
        |edema
        |myalgia
        |malaise
        |diarrhea
        |constipation
        |weakness
        |numbness
        |tingling
        |drowsiness
        |insomnia
        |burning
        |palpitations
        |seizure

        # Vital / clinical findings
        |tachycardia
        |tachypnea
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


# ============================================================
# SENTENCE / PRESCRIPTION LINE SPLITTING
# ============================================================

SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")


# ============================================================
# DRUG DICTIONARY
# ============================================================

def _load_drug_pattern(dict_path: Path = None) -> re.Pattern:
    """
    Load medication names from data/drug_dictionary.txt.

    Longer medication names are matched first.

    Examples:
        Fluticasone Propionate
        Fluticasone

    The longer name is preferred.
    """

    dict_path = dict_path or (_DATA_DIR / "drug_dictionary.txt")

    if not dict_path.exists():
        raise FileNotFoundError(
            f"Drug dictionary not found: {dict_path}"
        )

    with open(dict_path, encoding="utf-8") as f:
        names = [
            line.strip()
            for line in f
            if line.strip() and not line.lstrip().startswith("#")
        ]

    # Remove duplicates while preserving case-insensitive uniqueness.
    unique_names = {}
    for name in names:
        unique_names[name.lower()] = name

    names = list(unique_names.values())

    # Longest first.
    names.sort(key=len, reverse=True)

    if not names:
        raise ValueError(
            f"Drug dictionary is empty: {dict_path}"
        )

    escaped = "|".join(
        re.escape(name)
        for name in names
    )

    # Lookarounds instead of only \b.
    #
    # This handles:
    #   Amoxicillin-Clavulanate
    #   Fluticasone Propionate
    #
    # without matching inside another word.
    pattern = (
        rf"(?<!\w)(?:{escaped})(?!\w)"
    )

    return re.compile(
        pattern,
        re.IGNORECASE,
    )


# ============================================================
# RULE-BASED NER
# ============================================================

class RuleBasedNER:
    """
    Baseline Model #1:
    Rule / Regex-based Named Entity Recognition.
    """

    def __init__(self, dict_path: Path = None):
        self.drug_pattern = _load_drug_pattern(dict_path)

    # ========================================================
    # SENTENCE HELPERS
    # ========================================================

    @staticmethod
    def _sentence_spans(text: str):
        """
        Return character spans for each sentence / prescription line.
        """

        spans = []
        start = 0

        for match in SENTENCE_SPLIT_RE.finditer(text):
            end = match.start()

            if text[start:end].strip():
                spans.append((start, end))

            start = match.end()

        if text[start:].strip():
            spans.append((start, len(text)))

        return spans

    @staticmethod
    def _sentence_of(position: int, sentence_spans):
        for i, (start, end) in enumerate(sentence_spans):
            if start <= position < end:
                return i

        return -1

    # ========================================================
    # DURATION VALIDATION
    # ========================================================

    @staticmethod
    def _is_symptom_duration_context(
        duration_start: int,
        text: str,
        symptom_spans: List[Entity],
    ) -> bool:
        """
        Detect constructions such as:

            fever for 3 days
            cough for 5 days
            chest pain lasting 2 days
            headache since 3 days

        These are symptom durations, NOT treatment durations.
        """

        window_start = max(0, duration_start - 100)

        before = text[window_start:duration_start]

        pattern = re.compile(
            r"""
            (?:
                \b(?:has\s+been\s+present|"
                r"is\s+present|started|began)?\s*
                (?:for|lasting\s+for|since)
            )
            \s*$
            """,
            re.IGNORECASE | re.VERBOSE,
        )

        # First check whether the immediate text ends in:
        # "for", "lasting for", or "since".
        if not re.search(
            r"(?:\bfor|\b(?:lasting\s+)?for|\bsince)\s*$",
            before,
            re.IGNORECASE,
        ):
            return False

        # Then verify a symptom occurs nearby before the duration.
        for symptom in symptom_spans:
            if symptom.start < window_start:
                continue

            if symptom.start >= duration_start:
                continue

            gap = text[symptom.end:duration_start]

            if re.fullmatch(
                r"\s+(?:has\s+been\s+present\s+)?"
                r"(?:for|lasting\s+for|since)\s*",
                gap,
                re.IGNORECASE,
            ):
                return True

        return False

    @staticmethod
    def _has_treatment_anchor_before(
        duration_start: int,
        text: str,
        medication_spans: List[Entity],
        dosage_spans: List[Entity],
        frequency_spans: List[Entity],
    ) -> bool:
        """
        Determine whether a treatment-related entity appears
        before the duration.

        Example:

            Amoxicillin 500 mg TID x 7 days
            ^ medication
                       ^ dosage
                           ^ frequency
                                ^ duration

        A medication/dosage/frequency before the duration is
        much stronger evidence than an unrelated medication
        appearing later.
        """

        anchors = (
            medication_spans
            + dosage_spans
            + frequency_spans
        )

        previous = [
            entity
            for entity in anchors
            if entity.end <= duration_start
        ]

        if not previous:
            return False

        nearest = max(
            previous,
            key=lambda entity: entity.end,
        )

        distance = duration_start - nearest.end

        # Prescription instructions can be reasonably long,
        # but don't associate distant clinical text.
        return distance <= 120

    @staticmethod
    def _has_treatment_signal_nearby(
        duration_start: int,
        duration_end: int,
        text: str,
    ) -> bool:
        """
        Detect explicit treatment-duration language.

        Strong signals:
            x 7 days
            for 7 days
            for two weeks
            day course
        """

        duration_text = text[duration_start:duration_end]

        if re.match(
            r"\s*(?:x|for)\b",
            duration_text,
            re.IGNORECASE,
        ):
            return True

        if re.search(
            r"\bcourse\b",
            duration_text,
            re.IGNORECASE,
        ):
            return True

        # Look immediately before duration for treatment wording.
        before = text[
            max(0, duration_start - 40):duration_start
        ]

        if re.search(
            r"""
            \b
            (?:
                take
                |taking
                |continue
                |use
                |apply
                |prescribed
                |treat
                |treatment
            )
            [^.!?\n]{0,35}
            $ 
            """,
            before,
            re.IGNORECASE | re.VERBOSE,
        ):
            return True

        return False

    def _valid_treatment_duration(
        self,
        duration_start: int,
        duration_end: int,
        text: str,
        medication_spans: List[Entity],
        dosage_spans: List[Entity],
        frequency_spans: List[Entity],
        symptom_spans: List[Entity],
        sentence_spans,
    ) -> bool:
        """
        Decide whether a duration represents treatment duration.

        Examples:

            VALID:
                Amoxicillin 500mg TID x 7 days
                Metformin 500mg BID for 14 days

            INVALID:
                fever for 3 days
                chest pain for two days
                cough for 5 days
        """

        duration_sentence = self._sentence_of(
            duration_start,
            sentence_spans,
        )

        if duration_sentence == -1:
            return False

        # ----------------------------------------------------
        # Reject obvious symptom durations first.
        # ----------------------------------------------------

        if self._is_symptom_duration_context(
            duration_start,
            text,
            symptom_spans,
        ):
            return False

        # ----------------------------------------------------
        # Require a treatment anchor in the same sentence.
        # ----------------------------------------------------

        same_sentence_medications = [
            entity
            for entity in medication_spans
            if self._sentence_of(
                entity.start,
                sentence_spans,
            ) == duration_sentence
            and entity.end <= duration_start
        ]

        same_sentence_dosages = [
            entity
            for entity in dosage_spans
            if self._sentence_of(
                entity.start,
                sentence_spans,
            ) == duration_sentence
            and entity.end <= duration_start
        ]

        same_sentence_frequencies = [
            entity
            for entity in frequency_spans
            if self._sentence_of(
                entity.start,
                sentence_spans,
            ) == duration_sentence
            and entity.end <= duration_start
        ]

        # No treatment information before duration.
        if not (
            same_sentence_medications
            or same_sentence_dosages
            or same_sentence_frequencies
        ):
            return False

        # ----------------------------------------------------
        # Require the anchor to be reasonably close.
        # ----------------------------------------------------

        if not self._has_treatment_anchor_before(
            duration_start,
            text,
            same_sentence_medications,
            same_sentence_dosages,
            same_sentence_frequencies,
        ):
            return False

        # ----------------------------------------------------
        # Explicit treatment signal gets priority.
        # ----------------------------------------------------

        if self._has_treatment_signal_nearby(
            duration_start,
            duration_end,
            text,
        ):
            return True

        # ----------------------------------------------------
        # Standalone "7 days" / "two weeks"
        #
        # Accept only when medication/dosage/frequency is
        # immediately associated with it.
        # ----------------------------------------------------

        return True

    # ========================================================
    # ENTITY EXTRACTION
    # ========================================================

    def extract_entities(self, text: str) -> List[Entity]:

        if not text or not text.strip():
            return []

        spans: List[Entity] = []

        # ====================================================
        # MEDICATION
        # ====================================================

        medication_spans: List[Entity] = []

        for match in self.drug_pattern.finditer(text):

            entity = Entity(
                text=match.group(),
                label="MEDICATION",
                start=match.start(),
                end=match.end(),
            )

            spans.append(entity)
            medication_spans.append(entity)

        # ====================================================
        # DOSAGE
        # ====================================================

        dosage_spans: List[Entity] = []

        for match in DOSAGE_RE.finditer(text):

            entity = Entity(
                text=match.group(),
                label="DOSAGE",
                start=match.start(),
                end=match.end(),
            )

            spans.append(entity)
            dosage_spans.append(entity)

        # ====================================================
        # FREQUENCY
        # ====================================================

        frequency_spans: List[Entity] = []

        for match in FREQUENCY_RE.finditer(text):

            entity = Entity(
                text=match.group(),
                label="FREQUENCY",
                start=match.start(),
                end=match.end(),
            )

            spans.append(entity)
            frequency_spans.append(entity)

        # ====================================================
        # SYMPTOMS
        # ====================================================

        symptom_spans: List[Entity] = []

        for match in SYMPTOM_HINTS.finditer(text):

            entity = Entity(
                text=match.group(),
                label="SYMPTOM",
                start=match.start(),
                end=match.end(),
            )

            spans.append(entity)
            symptom_spans.append(entity)

        # ====================================================
        # DURATIONS
        # ====================================================

        sentence_spans = self._sentence_spans(text)

        for match in DURATION_RE.finditer(text):

            if self._valid_treatment_duration(
                duration_start=match.start(),
                duration_end=match.end(),
                text=text,
                medication_spans=medication_spans,
                dosage_spans=dosage_spans,
                frequency_spans=frequency_spans,
                symptom_spans=symptom_spans,
                sentence_spans=sentence_spans,
            ):

                spans.append(
                    Entity(
                        text=match.group(),
                        label="DURATION",
                        start=match.start(),
                        end=match.end(),
                    )
                )

        # ====================================================
        # OVERLAP RESOLUTION
        # ====================================================

        # Sort:
        #   1. earliest start
        #   2. longest entity first
        spans.sort(
            key=lambda entity: (
                entity.start,
                -(entity.end - entity.start),
            )
        )

        resolved: List[Entity] = []

        for entity in spans:

            overlaps = False

            for existing in resolved:

                if (
                    entity.start < existing.end
                    and entity.end > existing.start
                ):
                    overlaps = True
                    break

            if not overlaps:
                resolved.append(entity)

        # Final deterministic ordering.
        resolved.sort(
            key=lambda entity: entity.start
        )

        return resolved


# ============================================================
# TEST SUITE
# ============================================================

if __name__ == "__main__":

    ner = RuleBasedNER()

    test_cases = [

        # ----------------------------------------------------
        # 1. Compact prescription
        # ----------------------------------------------------

        "Amoxicillin 500mg TID x 7 days",

        # ----------------------------------------------------
        # 2. Route + frequency
        # ----------------------------------------------------

        "Metformin 500 mg PO BID",

        # ----------------------------------------------------
        # 3. PRN prescription
        # ----------------------------------------------------

        "Paracetamol 500mg q6h PRN",

        # ----------------------------------------------------
        # 4. Natural language
        # ----------------------------------------------------

        "Augmentin 625 mg three times a day for one week",

        # ----------------------------------------------------
        # 5. Morning and night
        # ----------------------------------------------------

        "Take 1 tablet morning and night",

        # ----------------------------------------------------
        # 6. Symptom duration ONLY
        # ----------------------------------------------------

        "Patient reports fever for 3 days",

        # ----------------------------------------------------
        # 7. Another symptom duration
        # ----------------------------------------------------

        "Patient has chest pain for two days",

        # ----------------------------------------------------
        # 8. Treatment + symptom
        # ----------------------------------------------------

        "Take Paracetamol 500 mg every 6 hours for 5 days for headache",

        # ----------------------------------------------------
        # 9. No duration
        # ----------------------------------------------------

        "Take Omeprazole 20 mg every morning before breakfast",

        # ----------------------------------------------------
        # 10. Multiple medications
        # ----------------------------------------------------

        """
        Amoxicillin 500mg TID x 7 days
        Metformin 500mg PO BID
        Paracetamol 500mg q6h PRN
        """,

        # ----------------------------------------------------
        # 11. Symptom first, medication later
        # ----------------------------------------------------

        "Fever for 3 days and taking Amoxicillin 500 mg TID",

        # ----------------------------------------------------
        # 12. Compact duration without "for"
        # ----------------------------------------------------

        "Amoxicillin 500 mg TID 7 days",

        # ----------------------------------------------------
        # 13. Combination dosage
        # ----------------------------------------------------

        "Amoxicillin-Clavulanate 875/125 mg twice daily for 10 days",

        # ----------------------------------------------------
        # 14. Multi-word medication
        # ----------------------------------------------------

        "Fluticasone Propionate nasal spray once daily",

        # ----------------------------------------------------
        # 15. Syrup
        # ----------------------------------------------------

        "Promethazine with DM syrup every 6 hours as needed",

        # ----------------------------------------------------
        # 16. Dosage range
        # ----------------------------------------------------

        "Take 2 sprays every morning for 14 days",

        # ----------------------------------------------------
        # 17. Duration range
        # ----------------------------------------------------

        "Take medication once daily for 10 to 14 days",

        # ----------------------------------------------------
        # 18. Day range
        # ----------------------------------------------------

        "Take one tablet daily on days two through five",
    ]

    for number, sample in enumerate(test_cases, start=1):

        print("\n" + "=" * 70)
        print(f"TEST CASE {number}")
        print("=" * 70)

        print(sample.strip())

        print("\nEntities:")

        entities = ner.extract_entities(sample)

        if not entities:
            print("No entities detected.")

        for entity in entities:
            print(
                f"{entity.label:12s} | "
                f"{entity.text}"
            )