"""
BioBERT Clinical NER - Load Trained Model
==========================================

This script loads the BioBERT model that was already fine-tuned
on Google Colab.

The trained model must be located at:

    models/biobert_model/

Expected files:

    config.json
    model.safetensors OR pytorch_model.bin
    tokenizer_config.json
    special_tokens_map.json
    vocab.txt
    label_maps.pkl

The model was trained for the following entities:

    MEDICATION
    DOSAGE
    FREQUENCY
    DURATION
    SYMPTOM

This script DOES NOT retrain BioBERT.

It loads the trained model and performs NER prediction.
"""

import sys
import pickle
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# TRAINED MODEL PATH
# =====================================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "biobert_model"
)


# =====================================================================
# IMPORTS
# =====================================================================

import torch

from transformers import (
    BertTokenizer,
    BertForTokenClassification,
)


# =====================================================================
# BIOBERT NER CLASS
# =====================================================================

class BioBERTNER:

    def __init__(
        self,
        model_path=MODEL_PATH,
        max_length=256,
    ):

        self.model_path = Path(model_path)

        self.max_length = max_length

        self.tokenizer = None
        self.model = None

        self.label2id = None
        self.id2label = None


    # -----------------------------------------------------------------
    # LOAD TRAINED MODEL
    # -----------------------------------------------------------------

    def load_model(self):

        print("\n" + "=" * 70)
        print("LOADING TRAINED BIOBERT MODEL")
        print("=" * 70)

        print(
            f"\nModel path:\n{self.model_path}"
        )


        # -------------------------------------------------------------
        # CHECK MODEL DIRECTORY
        # -------------------------------------------------------------

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"\nBioBERT model directory does not exist:\n"
                f"{self.model_path}\n\n"
                f"Copy your trained 'biobert_model' folder "
                f"from Google Colab into:\n"
                f"{PROJECT_ROOT / 'models'}"
            )


        # -------------------------------------------------------------
        # CHECK REQUIRED FILES
        # -------------------------------------------------------------

        required_files = [
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
            "label_maps.pkl",
        ]

        for filename in required_files:

            file_path = (
                self.model_path / filename
            )

            if not file_path.exists():

                raise FileNotFoundError(
                    f"\nRequired model file missing:\n"
                    f"{file_path}"
                )


        # -------------------------------------------------------------
        # LOAD LABEL MAPPINGS
        # -------------------------------------------------------------

        print("\nLoading label mappings...")

        label_map_path = (
            self.model_path
            / "label_maps.pkl"
        )

        with open(
            label_map_path,
            "rb",
        ) as f:

            maps = pickle.load(f)

        self.label2id = maps["label2id"]

        self.id2label = maps["id2label"]


        print("\nLabels:")

        for idx in sorted(
            self.id2label,
            key=lambda x: int(x),
        ):

            print(
                f"  {idx}: "
                f"{self.id2label[idx]}"
            )


        # -------------------------------------------------------------
        # LOAD TOKENIZER
        # -------------------------------------------------------------

        print("\nLoading trained tokenizer...")

        self.tokenizer = (
            BertTokenizer.from_pretrained(
                str(self.model_path),
                use_fast=False,
            )
        )

        print(
            "✓ Tokenizer loaded successfully"
        )


        # -------------------------------------------------------------
        # LOAD TRAINED MODEL
        # -------------------------------------------------------------

        print("\nLoading trained BioBERT weights...")

        self.model = (
            BertForTokenClassification.from_pretrained(
                str(self.model_path)
            )
        )


        # -------------------------------------------------------------
        # DEVICE
        # -------------------------------------------------------------

        if torch.cuda.is_available():

            self.device = torch.device(
                "cuda"
            )

            print(
                f"\n✓ GPU available: "
                f"{torch.cuda.get_device_name(0)}"
            )

        else:

            self.device = torch.device(
                "cpu"
            )

            print(
                "\n✓ Using CPU"
            )


        self.model.to(self.device)

        self.model.eval()


        print(
            "\n✓ Trained BioBERT model loaded successfully"
        )

        print(
            f"✓ Device: {self.device}"
        )

        return self.model


    # -----------------------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------------------

    def predict(self, text):

        if self.model is None:

            raise ValueError(
                "Model has not been loaded. "
                "Call load_model() first."
            )


        if not text or not text.strip():

            return {}


        # -------------------------------------------------------------
        # WHITESPACE TOKENIZATION
        # -------------------------------------------------------------

        tokens = text.split()


        # -------------------------------------------------------------
        # TOKENIZE
        # -------------------------------------------------------------

        encoded = self.tokenizer(
            tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )


        # -------------------------------------------------------------
        # GET WORD IDS
        # -------------------------------------------------------------

        word_ids = encoded.word_ids(
            batch_index=0
        )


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
        # GET PREDICTIONS
        # -------------------------------------------------------------

        predictions = torch.argmax(
            outputs.logits,
            dim=2,
        )[0].tolist()


        # -------------------------------------------------------------
        # EXTRACT ENTITIES
        # -------------------------------------------------------------

        entities = {}

        current_entity = None
        current_text = []

        seen_words = set()


        for word_idx, pred_id in zip(
            word_ids,
            predictions,
        ):

            # Special tokens
            if word_idx is None:

                continue


            # Skip continuation subwords
            if word_idx in seen_words:

                continue


            seen_words.add(word_idx)


            if word_idx >= len(tokens):

                continue


            token = tokens[word_idx]


            # ---------------------------------------------------------
            # PREDICTED LABEL
            # ---------------------------------------------------------

            label = self.id2label[
                int(pred_id)
            ]


            # ---------------------------------------------------------
            # BEGIN ENTITY
            # ---------------------------------------------------------

            if label.startswith("B-"):

                # Save previous entity
                if current_entity:

                    entities.setdefault(
                        current_entity,
                        [],
                    ).append(
                        " ".join(current_text)
                    )


                current_entity = label[2:]

                current_text = [token]


            # ---------------------------------------------------------
            # CONTINUE ENTITY
            # ---------------------------------------------------------

            elif (
                label.startswith("I-")
                and current_entity == label[2:]
            ):

                current_text.append(token)


            # ---------------------------------------------------------
            # OUTSIDE ENTITY
            # ---------------------------------------------------------

            else:

                if current_entity:

                    entities.setdefault(
                        current_entity,
                        [],
                    ).append(
                        " ".join(current_text)
                    )


                current_entity = None

                current_text = []


        # -------------------------------------------------------------
        # SAVE FINAL ENTITY
        # -------------------------------------------------------------

        if current_entity and current_text:

            entities.setdefault(
                current_entity,
                [],
            ).append(
                " ".join(current_text)
            )


        return entities


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("\n" + "=" * 70)
    print("CLINICAL NER - TRAINED BIOBERT")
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
        model_path=MODEL_PATH,
        max_length=256,
    )


    # -----------------------------------------------------------------
    # LOAD TRAINED MODEL
    # -----------------------------------------------------------------

    ner.load_model()


    # -----------------------------------------------------------------
    # TEST PREDICTION
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("TEST PREDICTION")
    print("=" * 70)


    test_text = (
        "Patient was prescribed Metformin "
        "500mg twice daily for diabetes"
    )


    print(
        f"\nInput text:\n{test_text}"
    )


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


    except Exception as e:

        print(
            "\nPrediction error:"
        )

        print(
            repr(e)
        )


    # -----------------------------------------------------------------
    # COMPLETE
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("BIOBERT MODEL READY")
    print("=" * 70)

    print(
        "\nThe trained BioBERT model is being "
        "used for inference."
    )

    print(
        f"\nModel location:\n{MODEL_PATH}"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()