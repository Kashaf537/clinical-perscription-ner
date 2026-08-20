"""
BioBERT Clinical NER - Hugging Face Inference
==============================================

Loads the fine-tuned clinical BioBERT model directly from Hugging Face:

    Kashaf23/clinical-prescription-biobert

This script DOES NOT train the model.

Supported entities:
    MEDICATION
    DOSAGE
    FREQUENCY
    DURATION
    SYMPTOM

Public interface used by pipeline.py:

    BioBERTNER()
    BioBERTNER.load_model()
    BioBERTNER.predict(text)
    BioBERTNER.extract_entities(text)

The pipeline can therefore remain model-independent.
"""

# =====================================================================
# IMPORTS
# =====================================================================

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# HUGGING FACE MODEL
# =====================================================================

MODEL_NAME = "Kashaf23/clinical-prescription-biobert"

MAX_LENGTH = 256


# =====================================================================
# IMPORTS
# =====================================================================

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
)


# =====================================================================
# BIOBERT NER CLASS
# =====================================================================

class BioBERTNER:

    def __init__(
        self,
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
    ):

        self.model_name = model_name
        self.max_length = max_length

        self.tokenizer = None
        self.model = None

        self.device = None

        self.label2id = {}
        self.id2label = {}

        self.loaded = False


    # =================================================================
    # LOAD MODEL
    # =================================================================

    def load_model(self):

        print("\n" + "=" * 70)
        print("LOADING FINE-TUNED BIOBERT MODEL")
        print("=" * 70)

        print(
            f"\nHugging Face model:\n"
            f"{self.model_name}"
        )

        # -------------------------------------------------------------
        # DEVICE
        # -------------------------------------------------------------

        if torch.cuda.is_available():

            self.device = torch.device("cuda")

            print(
                f"\n✓ GPU available: "
                f"{torch.cuda.get_device_name(0)}"
            )

        else:

            self.device = torch.device("cpu")

            print("\n✓ Using CPU")


        # -------------------------------------------------------------
        # LOAD TOKENIZER
        # -------------------------------------------------------------

        print("\nLoading tokenizer from Hugging Face...")

        try:

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=True,
            )

        except Exception:

            print(
                "Fast tokenizer unavailable. "
                "Trying standard tokenizer..."
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=False,
            )

        print("✓ Tokenizer loaded successfully")


        # -------------------------------------------------------------
        # LOAD MODEL
        # -------------------------------------------------------------

        print("\nLoading BioBERT token-classification model...")

        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_name
        )

        print("✓ Model weights loaded successfully")


        # -------------------------------------------------------------
        # LABEL MAPPINGS
        # -------------------------------------------------------------

        self._load_label_mappings()


        # -------------------------------------------------------------
        # MOVE MODEL TO DEVICE
        # -------------------------------------------------------------

        self.model.to(self.device)

        self.model.eval()

        self.loaded = True


        # -------------------------------------------------------------
        # DISPLAY LABELS
        # -------------------------------------------------------------

        print("\nModel labels:")

        for idx in sorted(self.id2label):

            print(
                f"  {idx}: {self.id2label[idx]}"
            )


        print(
            "\n✓ Fine-tuned BioBERT model loaded successfully"
        )

        print(
            f"✓ Device: {self.device}"
        )

        print(
            f"✓ Max sequence length: {self.max_length}"
        )

        print(
            f"✓ Hugging Face model: {self.model_name}"
        )

        return self.model


    # =================================================================
    # LOAD LABEL MAPPINGS
    # =================================================================

    def _load_label_mappings(self):

        """
        Obtain label mappings directly from the Hugging Face model
        configuration.

        This means a local label_maps.pkl file is NOT required.
        """

        if self.model is None:

            return


        config = self.model.config


        # -------------------------------------------------------------
        # id2label
        # -------------------------------------------------------------

        config_id2label = getattr(
            config,
            "id2label",
            None,
        )

        if config_id2label:

            self.id2label = {
                int(key): str(value)
                for key, value in config_id2label.items()
            }


        # -------------------------------------------------------------
        # label2id
        # -------------------------------------------------------------

        config_label2id = getattr(
            config,
            "label2id",
            None,
        )

        if config_label2id:

            self.label2id = {
                str(key): int(value)
                for key, value in config_label2id.items()
            }


        # -------------------------------------------------------------
        # FALLBACK
        # -------------------------------------------------------------

        if not self.id2label:

            num_labels = getattr(
                config,
                "num_labels",
                0,
            )

            self.id2label = {
                idx: str(idx)
                for idx in range(num_labels)
            }


        if not self.label2id:

            self.label2id = {
                label: idx
                for idx, label in self.id2label.items()
            }


    # =================================================================
    # PREDICT
    # =================================================================

    def predict(self, text):

        """
        Run BioBERT NER inference.

        Returns:

            {
                "MEDICATION": ["Metformin"],
                "DOSAGE": ["500mg"],
                "FREQUENCY": ["twice daily"]
            }
        """

        # -------------------------------------------------------------
        # CHECK MODEL
        # -------------------------------------------------------------

        if not self.loaded or self.model is None:

            raise ValueError(
                "BioBERT model has not been loaded. "
                "Call load_model() first."
            )


        # -------------------------------------------------------------
        # VALIDATE TEXT
        # -------------------------------------------------------------

        if text is None:

            return {}


        text = str(text).strip()


        if not text:

            return {}


        # -------------------------------------------------------------
        # TOKENIZATION
        # -------------------------------------------------------------

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )


        # -------------------------------------------------------------
        # OFFSET MAPPING
        # -------------------------------------------------------------

        offset_mapping = encoded.pop(
            "offset_mapping"
        )[0]


        # -------------------------------------------------------------
        # MOVE INPUTS TO DEVICE
        # -------------------------------------------------------------

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }


        # -------------------------------------------------------------
        # MODEL INFERENCE
        # -------------------------------------------------------------

        with torch.no_grad():

            outputs = self.model(
                **encoded
            )


        # -------------------------------------------------------------
        # PREDICT LABEL IDS
        # -------------------------------------------------------------

        predictions = torch.argmax(
            outputs.logits,
            dim=-1,
        )[0].cpu().tolist()


        # -------------------------------------------------------------
        # CONVERT TOKEN PREDICTIONS TO WORD/ENTITY SPANS
        # -------------------------------------------------------------

        token_entities = []

        for token_idx, pred_id in enumerate(
            predictions
        ):

            start, end = offset_mapping[
                token_idx
            ].tolist()


            # ---------------------------------------------------------
            # SPECIAL TOKENS
            # ---------------------------------------------------------

            if start == end:

                continue


            # ---------------------------------------------------------
            # LABEL
            # ---------------------------------------------------------

            label = self.id2label.get(
                int(pred_id),
                "O",
            )


            if label is None:

                label = "O"


            label = str(label)


            # ---------------------------------------------------------
            # IGNORE OUTSIDE LABEL
            # ---------------------------------------------------------

            if label.upper() == "O":

                continue


            # ---------------------------------------------------------
            # TEXT SPAN
            # ---------------------------------------------------------

            entity_text = text[
                start:end
            ].strip()


            if not entity_text:

                continue


            token_entities.append(
                {
                    "label": label,
                    "text": entity_text,
                    "start": start,
                    "end": end,
                }
            )


        # -------------------------------------------------------------
        # MERGE BIO SUBTOKENS INTO ENTITIES
        # -------------------------------------------------------------

        entities = self._merge_token_entities(
            token_entities
        )


        # -------------------------------------------------------------
        # CONVERT TO DICTIONARY FORMAT
        # -------------------------------------------------------------

        result = {}

        for entity in entities:

            label = self._normalize_label(
                entity["label"]
            )

            entity_text = entity["text"].strip()


            if not entity_text:

                continue


            if label == "O":

                continue


            result.setdefault(
                label,
                []
            ).append(
                entity_text
            )


        # -------------------------------------------------------------
        # REMOVE DUPLICATES
        # -------------------------------------------------------------

        for label in result:

            unique_values = []

            seen = set()

            for value in result[label]:

                key = value.lower().strip()

                if key not in seen:

                    seen.add(key)

                    unique_values.append(
                        value
                    )

            result[label] = unique_values


        return result


    # =================================================================
    # MERGE TOKEN ENTITIES
    # =================================================================

    def _merge_token_entities(
        self,
        token_entities,
    ):

        """
        Merge B- and I- tokens into complete entities.

        Example:

            B-MEDICATION -> Metformin
            I-MEDICATION -> 500

        becomes:

            MEDICATION -> "Metformin 500"
        """

        merged = []

        current = None


        for item in token_entities:

            label = item["label"]

            text = item["text"]

            start = item["start"]

            end = item["end"]


            # ---------------------------------------------------------
            # B-LABEL
            # ---------------------------------------------------------

            if label.startswith("B-"):

                if current is not None:

                    merged.append(
                        current
                    )


                current = {
                    "label": label,
                    "text": text,
                    "start": start,
                    "end": end,
                }

                continue


            # ---------------------------------------------------------
            # I-LABEL
            # ---------------------------------------------------------

            if label.startswith("I-"):

                entity_type = label[2:]


                if (
                    current is not None
                    and self._get_entity_type(
                        current["label"]
                    ) == entity_type
                ):

                    # Determine spacing.
                    if (
                        current["end"] <= start
                    ):

                        separator = " "

                    else:

                        separator = ""


                    current["text"] += (
                        separator + text
                    )

                    current["end"] = end

                else:

                    # Invalid I-token without
                    # matching B-token.
                    if current is not None:

                        merged.append(
                            current
                        )


                    current = {
                        "label": "B-" + entity_type,
                        "text": text,
                        "start": start,
                        "end": end,
                    }

                continue


            # ---------------------------------------------------------
            # NON-BIO LABEL
            # ---------------------------------------------------------

            if label not in ("O", ""):

                if current is not None:

                    merged.append(
                        current
                    )


                current = {
                    "label": label,
                    "text": text,
                    "start": start,
                    "end": end,
                }

            else:

                if current is not None:

                    merged.append(
                        current
                    )

                    current = None


        # -------------------------------------------------------------
        # FINAL ENTITY
        # -------------------------------------------------------------

        if current is not None:

            merged.append(
                current
            )


        return merged


    # =================================================================
    # GET ENTITY TYPE
    # =================================================================

    @staticmethod
    def _get_entity_type(label):

        label = str(label)

        if label.startswith("B-"):

            return label[2:]

        if label.startswith("I-"):

            return label[2:]

        return label


    # =================================================================
    # NORMALIZE LABEL
    # =================================================================

    @staticmethod
    def _normalize_label(label):

        label = str(label).strip().upper()


        if label.startswith("B-"):

            label = label[2:]


        elif label.startswith("I-"):

            label = label[2:]


        return label


    # =================================================================
    # EXTRACT ENTITIES
    # =================================================================

    def extract_entities(
        self,
        text,
    ):

        """
        Pipeline-compatible interface.

        pipeline.py expects:

            extract_entities(text)

        This method automatically loads the model if necessary.
        """

        if not self.loaded:

            self.load_model()


        return self.predict(
            text
        )


# =====================================================================
# MAIN TEST
# =====================================================================

def main():

    print("\n" + "=" * 70)
    print("CLINICAL NER - FINE-TUNED BIOBERT")
    print("=" * 70)


    # -----------------------------------------------------------------
    # ENVIRONMENT
    # -----------------------------------------------------------------

    print("\nEnvironment:")

    print(
        f"PyTorch version: "
        f"{torch.__version__}"
    )

    print(
        f"CUDA available: "
        f"{torch.cuda.is_available()}"
    )


    # -----------------------------------------------------------------
    # CREATE NER OBJECT
    # -----------------------------------------------------------------

    ner = BioBERTNER(
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
    )


    # -----------------------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------------------

    try:

        ner.load_model()

    except Exception as error:

        print(
            "\n❌ Failed to load BioBERT:"
        )

        print(
            repr(error)
        )

        raise


    # -----------------------------------------------------------------
    # TEST TEXT
    # -----------------------------------------------------------------

    test_text = (
        "Patient was prescribed Metformin "
        "500mg twice daily for diabetes "
        "for 7 days."
    )


    print("\n" + "=" * 70)
    print("TEST PREDICTION")
    print("=" * 70)


    print(
        f"\nInput text:\n{test_text}"
    )


    # -----------------------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------------------

    try:

        entities = ner.predict(
            test_text
        )


        print(
            "\nExtracted entities:"
        )


        if entities:

            for entity_type, values in (
                entities.items()
            ):

                print(
                    f"\n{entity_type}:"
                )

                for value in values:

                    print(
                        f"  - {value}"
                    )

        else:

            print(
                "No entities detected."
            )


    except Exception as error:

        print(
            "\n❌ Prediction error:"
        )

        print(
            repr(error)
        )

        raise


    # -----------------------------------------------------------------
    # COMPLETE
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("BIOBERT MODEL READY")
    print("=" * 70)

    print(
        f"\nHugging Face model:\n"
        f"{MODEL_NAME}"
    )

    print(
        f"\nDevice:\n"
        f"{ner.device}"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()