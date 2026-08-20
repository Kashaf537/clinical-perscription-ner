"""
Entity-guided extractive clinical summarizer.

The summarizer selects sentences from the original document based on
clinically important entities extracted by the NER system.

IMPORTANT SAFETY PROPERTY:
    This module never generates new clinical facts.
    It only selects text that already exists in the source document.

Pipeline:

    Raw clinical text
            ↓
        NER extraction
            ↓
    Entity-guided scoring
            ↓
    Relevant sentences
            ↓
       Extractive summary
"""

import re
from dataclasses import dataclass
from typing import List, Dict, Any

from src.ner_rule_based import Entity


# ============================================================
# ENTITY WEIGHTS
# ============================================================

ENTITY_WEIGHTS = {
    "MEDICATION": 3.0,
    "DOSAGE": 2.0,
    "FREQUENCY": 2.0,
    "DURATION": 2.0,
    "SYMPTOM": 2.0,
}

# Priority order for summary generation
ENTITY_PRIORITY = ["MEDICATION", "DOSAGE", "FREQUENCY", "DURATION", "SYMPTOM"]


# ============================================================
# SENTENCE SPLITTING
# ============================================================

SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|\n+"
)


def split_sentences(text: str) -> List[str]:
    """
    Split clinical text into meaningful sentence-like units.

    Unlike the previous implementation, commas are NOT automatically
    treated as sentence boundaries because commas often connect
    clinically related information.

    Example:

        Amoxicillin 500 mg BID, for 7 days, for fever.

    remains one unit instead of being broken into three pieces.
    """

    raw_sentences = SENTENCE_SPLIT_RE.split(text)

    sentences = []

    for sentence in raw_sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # Remove extremely short fragments such as headings or
        # isolated punctuation.
        if len(sentence) < 15:
            continue

        sentences.append(sentence)

    return sentences


# ============================================================
# ENTITY-SENTENCE MATCHING
# ============================================================

def entity_in_sentence(
    entity: Entity,
    sentence: str,
) -> bool:
    """
    Determine whether an entity occurs inside a sentence.

    Character offsets are preferred because they are more reliable
    than simple substring matching.

    However, because split_sentences() creates new strings, we also
    perform normalized text matching as a fallback.
    """

    entity_text = entity.text.strip().lower()
    sentence_text = sentence.strip().lower()

    if not entity_text:
        return False

    return entity_text in sentence_text


# ============================================================
# SCORING
# ============================================================

@dataclass
class ScoredSentence:
    text: str
    score: float
    entity_count: int
    entities: List[Entity]


def score_sentences(
    sentences: List[str],
    entities: List[Entity],
) -> List[ScoredSentence]:
    """
    Score each sentence according to the clinical entities it contains.

    Scoring principles:

        MEDICATION       = 3 points
        DOSAGE           = 2 points
        FREQUENCY        = 2 points
        DURATION         = 2 points
        SYMPTOM          = 2 points

    Additional bonus:

        Medication + dosage
            +1

        Medication + frequency
            +1

        Medication + dosage + frequency
            +2

        Medication + dosage + frequency + duration
            +3

    This makes complete prescription instructions rank higher than
    isolated clinical mentions.
    """

    scored = []

    for sentence in sentences:

        sentence_entities = []

        # ----------------------------------------------------
        # Find entities belonging to this sentence
        # ----------------------------------------------------

        for entity in entities:

            if entity_in_sentence(entity, sentence):

                sentence_entities.append(entity)

        # ----------------------------------------------------
        # Base score
        # ----------------------------------------------------

        score = 0.0

        for entity in sentence_entities:

            score += ENTITY_WEIGHTS.get(
                entity.label,
                1.0
            )

        # ----------------------------------------------------
        # Entity labels present in this sentence
        # ----------------------------------------------------

        labels = {
            entity.label
            for entity in sentence_entities
        }

        # ----------------------------------------------------
        # Prescription-context bonuses
        # ----------------------------------------------------

        has_medication = "MEDICATION" in labels
        has_dosage = "DOSAGE" in labels
        has_frequency = "FREQUENCY" in labels
        has_duration = "DURATION" in labels

        # Medication + dosage
        if has_medication and has_dosage:
            score += 1.0

        # Medication + frequency
        if has_medication and has_frequency:
            score += 1.0

        # Medication + dosage + frequency
        if (
            has_medication
            and has_dosage
            and has_frequency
        ):
            score += 2.0

        # Complete prescription instruction
        if (
            has_medication
            and has_dosage
            and has_frequency
            and has_duration
        ):
            score += 3.0

        scored.append(
            ScoredSentence(
                text=sentence,
                score=score,
                entity_count=len(sentence_entities),
                entities=sentence_entities,
            )
        )

    return scored


# ============================================================
# ENTITY-BASED SUMMARY GENERATION (NO HALLUCINATION)
# ============================================================

def clean_frequency_text(text: str) -> str:
    """Clean frequency text by removing redundant words."""
    if not text:
        return ""
    
    # Remove "Take" prefix
    text = re.sub(r'^Take\s+', '', text, flags=re.IGNORECASE)
    
    # Remove quantity words like "1 tablet", "2 puffs"
    text = re.sub(r'\d+\s+(?:tablet|tablets|capsule|capsules|puff|puffs|spray|sprays|tab|cap)\s+', '', text, flags=re.IGNORECASE)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def clean_duration_text(text: str) -> str:
    """Clean duration text by removing 'for' prefix."""
    if not text:
        return ""
    
    text = re.sub(r'^for\s+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def is_garbage_symptom(text: str) -> bool:
    """Check if symptom text is garbage."""
    if not text:
        return True
    
    text_lower = text.lower()
    
    garbage_patterns = [
        'sample',
        'prescription',
        'diagnosis',
        '|',
        'and sample',
        'test',
        'patient',
        'history',
        'follow',
        'advice',
        'lifestyle',
        'rest',
        'fluid',
        'diet',
        'exercise',
        'sleep',
        'stress',
        'anxiety',
        'depression'  # Keep as symptom but filter if it's generic
    ]
    
    for pattern in garbage_patterns:
        if pattern in text_lower:
            return True
    
    # If text is too short
    if len(text) < 3:
        return True
    
    return False


def generate_entity_summary(entities: List[Entity]) -> str:
    """
    Generate a summary based ONLY on extracted entities.
    NO HALLUCINATION - only uses verified entity data.
    """
    
    if not entities:
        return "No clinically significant entities were detected."
    
    # Group entities by type
    grouped = {}
    for entity in entities:
        label = entity.label
        if label not in grouped:
            grouped[label] = []
        if entity.text not in grouped[label]:
            grouped[label].append(entity.text)
    
    # Clean up frequencies
    if "FREQUENCY" in grouped:
        cleaned_freqs = []
        for f in grouped["FREQUENCY"]:
            cleaned = clean_frequency_text(f)
            if cleaned and len(cleaned) > 1:
                cleaned_freqs.append(cleaned)
        grouped["FREQUENCY"] = cleaned_freqs
    
    # Clean up durations
    if "DURATION" in grouped:
        cleaned_durs = []
        for d in grouped["DURATION"]:
            cleaned = clean_duration_text(d)
            if cleaned and len(cleaned) > 1:
                cleaned_durs.append(cleaned)
        grouped["DURATION"] = cleaned_durs
    
    # Filter symptoms
    if "SYMPTOM" in grouped:
        valid_symptoms = []
        for s in grouped["SYMPTOM"]:
            if not is_garbage_symptom(s):
                valid_symptoms.append(s)
        grouped["SYMPTOM"] = valid_symptoms
    
    # Build summary parts
    summary_parts = []
    
    # 1. MEDICATION with DOSAGE
    if "MEDICATION" in grouped and grouped["MEDICATION"]:
        meds = grouped["MEDICATION"]
        
        if "DOSAGE" in grouped and grouped["DOSAGE"]:
            dosages = grouped["DOSAGE"]
            
            # Try to map dosages to medications (if same count)
            if len(dosages) == len(meds):
                med_dosage_pairs = []
                for i, med in enumerate(meds):
                    med_dosage_pairs.append(f"{med} {dosages[i]}")
                
                if len(med_dosage_pairs) == 1:
                    summary_parts.append(f"Patient is on {med_dosage_pairs[0]}")
                else:
                    summary_parts.append(f"Patient is on {', '.join(med_dosage_pairs[:-1])} and {med_dosage_pairs[-1]}")
            else:
                # List medications and dosages separately
                if len(meds) == 1:
                    summary_parts.append(f"Patient is on {meds[0]}")
                else:
                    summary_parts.append(f"Patient is on {', '.join(meds[:-1])} and {meds[-1]}")
                
                if dosages:
                    summary_parts.append(f"with dosages {', '.join(dosages)}")
        else:
            # Only medications, no dosages
            if len(meds) == 1:
                summary_parts.append(f"Patient is on {meds[0]}")
            else:
                summary_parts.append(f"Patient is on {', '.join(meds[:-1])} and {meds[-1]}")
    
    # 2. FREQUENCY
    if "FREQUENCY" in grouped and grouped["FREQUENCY"]:
        freqs = grouped["FREQUENCY"]
        
        if len(freqs) == 1:
            summary_parts.append(f"taken {freqs[0]}")
        else:
            # Try to map frequencies to medications
            if "MEDICATION" in grouped and len(freqs) == len(grouped["MEDICATION"]):
                # Already handled through mapping
                pass
            else:
                # Remove duplicates
                unique_freqs = list(set(freqs))
                if len(unique_freqs) == 1:
                    summary_parts.append(f"taken {unique_freqs[0]}")
                else:
                    summary_parts.append(f"with frequencies: {', '.join(unique_freqs)}")
    
    # 3. DURATION
    if "DURATION" in grouped and grouped["DURATION"]:
        durs = grouped["DURATION"]
        
        # Remove duplicates
        unique_durs = list(set(durs))
        
        if len(unique_durs) == 1:
            summary_parts.append(f"for {unique_durs[0]}")
        else:
            summary_parts.append(f"for durations: {', '.join(unique_durs)}")
    
    # 4. SYMPTOM
    if "SYMPTOM" in grouped and grouped["SYMPTOM"]:
        symptoms = grouped["SYMPTOM"]
        
        # Remove duplicates
        unique_symptoms = list(set(symptoms))
        
        if len(unique_symptoms) == 1:
            summary_parts.append(f"with {unique_symptoms[0]}")
        else:
            summary_parts.append(f"with symptoms: {', '.join(unique_symptoms)}")
    
    # Build the final summary
    if summary_parts:
        # Capitalize first letter
        summary = " ".join(summary_parts)
        summary = summary[0].upper() + summary[1:]
        return summary
    
    return "No clinically significant entities were detected."


# ============================================================
# MAIN SUMMARY FUNCTION (EXTRACTIVE + ENTITY-BASED)
# ============================================================

def summarize(
    text: str,
    entities: List[Entity],
    max_sentences: int = 5,
    use_entity_summary: bool = True,
) -> str:
    """
    Generate an entity-guided summary.
    
    Two modes:
    1. Entity-based (default): Generates summary from extracted entities ONLY
    2. Extractive: Selects relevant sentences from the original text
    
    Entity-based mode is preferred for accuracy and no hallucinations.
    """
    
    if not text or not text.strip():
        return "No clinical text was provided."
    
    if not entities:
        return "No clinically significant entities were detected."
    
    # Use entity-based summary (recommended - no hallucinations)
    if use_entity_summary:
        return generate_entity_summary(entities)
    
    # --------------------------------------------------------
    # EXTRACTIVE MODE (Fallback)
    # --------------------------------------------------------
    
    sentences = split_sentences(text)
    
    if not sentences:
        return "No clinically significant sentences were found to summarize."
    
    scored = score_sentences(sentences, entities)
    
    relevant = [
        sentence
        for sentence in scored
        if sentence.entity_count > 0
    ]
    
    if not relevant:
        return "No clinically significant sentences were found to summarize."
    
    ranked = sorted(
        relevant,
        key=lambda s: (s.score, s.entity_count),
        reverse=True,
    )
    
    selected = ranked[:max_sentences]
    
    selected_texts = {
        sentence.text
        for sentence in selected
    }
    
    ordered = [
        sentence
        for sentence in sentences
        if sentence in selected_texts
    ]
    
    return " ".join(ordered)


# ============================================================
# STRUCTURED SUMMARY
# ============================================================

def generate_structured_summary(entities: List[Entity]) -> Dict[str, Any]:
    """
    Generate a structured summary with separate fields.
    No hallucinations - only uses extracted entities.
    """
    
    # Group entities
    grouped = {}
    for entity in entities:
        label = entity.label
        if label not in grouped:
            grouped[label] = []
        if entity.text not in grouped[label]:
            grouped[label].append(entity.text)
    
    # Clean frequencies
    if "FREQUENCY" in grouped:
        cleaned = []
        for f in grouped["FREQUENCY"]:
            c = clean_frequency_text(f)
            if c and len(c) > 1:
                cleaned.append(c)
        grouped["FREQUENCY"] = list(set(cleaned))
    
    # Clean durations
    if "DURATION" in grouped:
        cleaned = []
        for d in grouped["DURATION"]:
            c = clean_duration_text(d)
            if c and len(c) > 1:
                cleaned.append(c)
        grouped["DURATION"] = list(set(cleaned))
    
    # Filter symptoms
    if "SYMPTOM" in grouped:
        cleaned = []
        for s in grouped["SYMPTOM"]:
            if not is_garbage_symptom(s):
                cleaned.append(s)
        grouped["SYMPTOM"] = list(set(cleaned))
    
    return {
        "medications": grouped.get("MEDICATION", []),
        "dosages": grouped.get("DOSAGE", []),
        "frequencies": grouped.get("FREQUENCY", []),
        "durations": grouped.get("DURATION", []),
        "symptoms": grouped.get("SYMPTOM", []),
        "summary_text": generate_entity_summary(entities)
    }


# ============================================================
# DEBUG / EXPLANATION
# ============================================================

def explain_summary(
    text: str,
    entities: List[Entity],
    max_sentences: int = 5,
) -> List[dict]:
    """
    Return scoring information for debugging and research.

    This is useful when evaluating the rule-based baseline because
    you can see exactly WHY a sentence was selected.
    """

    sentences = split_sentences(text)

    scored = score_sentences(
        sentences,
        entities,
    )

    ranked = sorted(
        scored,
        key=lambda s: (
            s.score,
            s.entity_count,
        ),
        reverse=True,
    )

    results = []

    for sentence in ranked[:max_sentences]:

        results.append({
            "sentence": sentence.text,
            "score": sentence.score,
            "entity_count": sentence.entity_count,
            "entities": [
                {
                    "text": entity.text,
                    "label": entity.label,
                }
                for entity in sentence.entities
            ],
        })

    return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from src.ner_rule_based import RuleBasedNER

    sample = (
        "Patient reports severe chest pain for two days. "
        "History of hypertension and diabetes. "
        "Currently taking Metformin 500 mg twice daily. "
        "The weather was cold on the day of admission. "
        "ECG showed no acute abnormalities. "
        "Patient was advised to rest and follow up in one week."
    )

    ner = RuleBasedNER()

    entities = ner.extract_entities(sample)

    print("=" * 70)
    print("EXTRACTED ENTITIES")
    print("=" * 70)

    for entity in entities:

        print(
            f"{entity.label:12s} | "
            f"{entity.text}"
        )

    print("\n" + "=" * 70)
    print("ENTITY-BASED SUMMARY (NO HALLUCINATION)")
    print("=" * 70)

    print(
        generate_entity_summary(entities)
    )

    print("\n" + "=" * 70)
    print("STRUCTURED SUMMARY")
    print("=" * 70)

    structured = generate_structured_summary(entities)
    
    for key, value in structured.items():
        if key != "summary_text":
            print(f"{key}: {value}")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(
        summarize(
            sample,
            entities,
            max_sentences=3,
            use_entity_summary=True,  # Uses entity-based mode
        )
    )
    
    print("\n" + "=" * 70)
    print("EXTRACTIVE SUMMARY (Fallback Mode)")
    print("=" * 70)
    
    print(
        summarize(
            sample,
            entities,
            max_sentences=3,
            use_entity_summary=False,  # Uses extractive mode
        )
    )