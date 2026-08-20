import os
import re
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.crf_ner import ClinicalCRFNER


class AdvancedClinicalCRF(ClinicalCRFNER):
    def __init__(self, model_path='models/crf_advanced.pkl'):
        super().__init__(model_path)
        self.drug_dict = self.load_drug_dictionary()
        self.dosage_patterns = re.compile(r'\b(\d+\.?\d*)\s*(mg|g|mcg|ml|unit|IU|tablet|cap|pill)\b', re.I)

    def load_drug_dictionary(self):
        """Load drug dictionary from file."""
        drug_dict = set()
        if os.path.exists('data/drug_dictionary.txt'):
            with open('data/drug_dictionary.txt', 'r') as f:
                for line in f:
                    drug_dict.add(line.strip().lower())
        return drug_dict

    def word2features_advanced(self, sent, i):
        """Extract enhanced features for a given word."""
        features = self.word2features(sent, i)

        word = sent[i][0].lower()

        features.update({
            'has_digit': bool(re.search(r'\d', word)),
            'has_hyphen': '-' in word,
            'has_slash': '/' in word,
            'has_decimal': '.' in word,
            'len': len(word),

            'is_drug': word in self.drug_dict,
            'is_drug_prefix': any(word.startswith(drug[:3]) for drug in self.drug_dict if len(drug) >= 3),

            'is_dosage': bool(self.dosage_patterns.search(word)),
            'contains_unit': bool(re.search(r'(mg|g|mcg|ml|unit|IU)', word, re.I)),

            'prefix_2': word[:2],
            'suffix_2': word[-2:],
            'prefix_3': word[:3],
            'suffix_3': word[-3:],
        })

        if i > 0:
            prev_word = sent[i - 1][0].lower()
            features.update({
                'prev_is_drug': prev_word in self.drug_dict,
                'prev_has_digit': bool(re.search(r'\d', prev_word)),
            })

        if i < len(sent) - 1:
            next_word = sent[i + 1][0].lower()
            features.update({
                'next_is_drug': next_word in self.drug_dict,
                'next_has_digit': bool(re.search(r'\d', next_word)),
            })

        return features

    def load_annotated_data(self, data_path='data/crf_training_data.json'):
        """
        Load prepared training data. NOTE: originally this took a directory
        path ('data/annotated') implying it would read raw annotation files
        directly, but that duplicated the conversion logic already built in
        scripts/09_prepare_crf_data.py. Reusing that same converted file
        here instead, so there's exactly one place that does text->BIO
        conversion, not two slightly-different copies of it.
        """
        return self.load_training_data(data_path)

    def prepare_training_data(self, sentences):
        """
        Build feature vectors using the ADVANCED features (drug dictionary
        lookups, dosage regex, character-level patterns) instead of the
        base class's plain word2features. This was the missing piece --
        word2features_advanced was defined but never actually called
        anywhere in the original file.
        """
        X = [[self.word2features_advanced(sent, i) for i in range(len(sent))] for sent in sentences]
        y = [self.sent2labels(sent) for sent in sentences]
        return X, y


def train_advanced_crf():
    """Train CRF with advanced features."""
    crf = AdvancedClinicalCRF()

    print("Loading training data...")
    try:
        sentences = crf.load_annotated_data()
    except FileNotFoundError:
        print("Training data not found! Run scripts/09_prepare_crf_data.py first")
        return

    print(f"Loaded {len(sentences)} sentences")

    X, y = crf.prepare_training_data(sentences)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    print("Training advanced CRF model...")
    crf.train(X_train, y_train, c1=0.1, c2=0.01, max_iterations=100)

    report, _ = crf.evaluate(X_test, y_test)
    print("\nAdvanced CRF Classification Report:")
    print(report)

    crf.save_model()
    print("Advanced CRF model saved!")


if __name__ == "__main__":
    train_advanced_crf()