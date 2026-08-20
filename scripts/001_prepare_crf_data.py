# scripts/001_prepare_crf_data.py

import json
import re
import nltk
from collections import defaultdict


INPUT_PATH = "data/annotated/auto_labeled_silver_resolved.json"
OUTPUT_PATH = "data/crf_training_data.json"


VALID_ENTITY_TYPES = {
    "MEDICATION",
    "DOSAGE",
    "FREQUENCY",
    "DURATION",
    "SYMPTOM",
}


# =========================================================
# NLTK
# =========================================================

def download_nltk_resources():

    resources = [
        "punkt",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
    ]

    for resource in resources:

        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


def get_pos_tag(token):

    try:
        return nltk.pos_tag([token])[0][1]

    except Exception:

        if token and token[0].isupper() and len(token) > 1:
            return "NNP"

        if token.isdigit():
            return "CD"

        if token.endswith("ing"):
            return "VBG"

        if token.endswith("ed"):
            return "VBD"

        if token.endswith("ly"):
            return "RB"

        return "NN"


# =========================================================
# TOKENIZATION WITH CHARACTER POSITIONS
# =========================================================

def tokenize_with_positions(text):

    """
    Tokenize the original text while preserving
    character start/end positions.

    This is important because the silver annotations
    use character offsets.
    """

    try:

        tokens = nltk.word_tokenize(text)

    except Exception:

        tokens = re.findall(
            r"\w+(?:[-./]\w+)*|[^\w\s]",
            text
        )

    token_spans = []

    search_position = 0

    for token in tokens:

        start = text.find(
            token,
            search_position
        )

        if start == -1:

            # Case-insensitive fallback
            start = text.lower().find(
                token.lower(),
                search_position
            )

        if start == -1:
            continue

        end = start + len(token)

        token_spans.append({
            "token": token,
            "start": start,
            "end": end,
            "label": "O"
        })

        search_position = end

    return token_spans


# =========================================================
# ASSIGN BIO LABELS FROM CHARACTER SPANS
# =========================================================

def assign_bio_labels(token_spans, entities):

    """
    Convert character-level entity spans into BIO labels.

    Example:

        Entity:
            "150 mg"
            DOSAGE

        Tokens:

            150 -> B-DOSAGE
            mg  -> I-DOSAGE
    """

    # Sort entities by start position
    entities = sorted(
        entities,
        key=lambda x: (
            x.get("start", 0),
            x.get("end", 0)
        )
    )

    occupied_tokens = set()

    for entity in entities:

        entity_start = entity.get("start")
        entity_end = entity.get("end")
        entity_label = entity.get("label")

        if entity_start is None or entity_end is None:
            continue

        if entity_label not in VALID_ENTITY_TYPES:
            continue

        overlapping_indices = []

        for i, token_info in enumerate(token_spans):

            token_start = token_info["start"]
            token_end = token_info["end"]

            # Token overlaps entity span
            if (
                token_start < entity_end
                and token_end > entity_start
            ):
                overlapping_indices.append(i)

        if not overlapping_indices:
            continue

        # -------------------------------------------------
        # Assign BIO
        # -------------------------------------------------

        for position, token_index in enumerate(
            overlapping_indices
        ):

            # Do not overwrite an already assigned span
            if token_index in occupied_tokens:
                continue

            if position == 0:

                token_spans[token_index]["label"] = (
                    f"B-{entity_label}"
                )

            else:

                token_spans[token_index]["label"] = (
                    f"I-{entity_label}"
                )

            occupied_tokens.add(token_index)


# =========================================================
# SPLIT INTO SENTENCES
# =========================================================

def convert_tokens_to_sentences(token_spans):

    sentences = []
    current_sentence = []

    for token_info in token_spans:

        token = token_info["token"]
        label = token_info["label"]

        if not token.strip():
            continue

        pos = get_pos_tag(token)

        current_sentence.append(
            (
                token,
                pos,
                label
            )
        )

        # Sentence boundary
        if token in [".", "!", "?"]:

            if current_sentence:

                sentences.append(
                    current_sentence
                )

            current_sentence = []

    # Remaining tokens
    if current_sentence:

        sentences.append(
            current_sentence
        )

    return sentences


# =========================================================
# MAIN
# =========================================================

def prepare_crf_training_data():

    print("=" * 70)
    print("PREPARING CRF DATA FROM 726 SILVER RECORDS")
    print("=" * 70)

    print(f"\nInput:")
    print(INPUT_PATH)

    print(f"\nOutput:")
    print(OUTPUT_PATH)

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    try:

        with open(
            INPUT_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            records = json.load(f)

    except FileNotFoundError:

        print("\nERROR: Input file not found.")
        print(INPUT_PATH)
        return

    except json.JSONDecodeError as e:

        print("\nERROR: Invalid JSON.")
        print(e)
        return

    print(
        f"\nRecords loaded: {len(records)}"
    )

    if len(records) == 726:

        print(
            "✓ Confirmed: 726 real records."
        )

    else:

        print(
            f"WARNING: Expected 726 records, "
            f"found {len(records)}."
        )

    # -----------------------------------------------------
    # Statistics
    # -----------------------------------------------------

    all_sentences = []

    processed_records = 0
    skipped_records = 0

    entity_counts = defaultdict(int)
    records_with_entity = defaultdict(int)

    # -----------------------------------------------------
    # Process records
    # -----------------------------------------------------

    for record_number, record in enumerate(
        records,
        start=1
    ):

        text = record.get("text", "")
        entities = record.get("entities", [])

        if not text.strip():

            skipped_records += 1
            continue

        # -------------------------------------------------
        # Tokenize while preserving offsets
        # -------------------------------------------------

        token_spans = tokenize_with_positions(text)

        if not token_spans:

            skipped_records += 1
            continue

        # -------------------------------------------------
        # Convert character spans → BIO
        # -------------------------------------------------

        assign_bio_labels(
            token_spans,
            entities
        )

        # -------------------------------------------------
        # Count entities
        # -------------------------------------------------

        record_entity_types = set()

        for token_info in token_spans:

            label = token_info["label"]

            if label != "O":

                entity_type = label.split(
                    "-",
                    1
                )[1]

                entity_counts[label] += 1

                record_entity_types.add(
                    entity_type
                )

        for entity_type in record_entity_types:

            records_with_entity[
                entity_type
            ] += 1

        # -------------------------------------------------
        # Sentence conversion
        # -------------------------------------------------

        sentences = convert_tokens_to_sentences(
            token_spans
        )

        all_sentences.extend(
            sentences
        )

        processed_records += 1

        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        if processed_records % 50 == 0:

            print(
                f"Processed "
                f"{processed_records}/"
                f"{len(records)} records..."
            )

    # =====================================================
    # SUMMARY
    # =====================================================

    print("\n")
    print("=" * 70)
    print("DATA PREPARATION SUMMARY")
    print("=" * 70)

    print(
        f"\nRecords in input       : "
        f"{len(records)}"
    )

    print(
        f"Records processed      : "
        f"{processed_records}"
    )

    print(
        f"Records skipped        : "
        f"{skipped_records}"
    )

    print(
        f"Sentences created      : "
        f"{len(all_sentences)}"
    )

    # -----------------------------------------------------
    # Entity distribution
    # -----------------------------------------------------

    print(
        "\nEntity distribution:"
    )

    for entity_type in sorted(
        VALID_ENTITY_TYPES
    ):

        b_count = entity_counts.get(
            f"B-{entity_type}",
            0
        )

        i_count = entity_counts.get(
            f"I-{entity_type}",
            0
        )

        total = b_count + i_count

        record_count = records_with_entity.get(
            entity_type,
            0
        )

        print(
            f"  {entity_type:12s}: "
            f"{total:6d} tokens "
            f"| {record_count:3d} records"
        )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_sentences,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n")
    print("=" * 70)
    print("SUCCESS")
    print("=" * 70)

    print(
        f"\nSaved:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "\nThe original silver annotations were "
        "converted from character spans to BIO."
    )

    print(
        "No regex re-labeling was performed."
    )

    print(
        "No head(200) restriction was used."
    )

    print(
        f"\n✓ {processed_records} records converted."
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    download_nltk_resources()

    prepare_crf_training_data()