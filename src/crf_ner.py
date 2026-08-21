"""
Shared base CRF model class -- extracted here so it's a real importable
module rather than being locked inside scripts/10_train_crf_model.py
(where its filename starting with a digit makes it awkward to import
from elsewhere, and where 11_crf_with_features.py and 16_compare_baselines.py
both need access to it).
"""

import os
import json
import pickle
import nltk
from pathlib import Path
from sklearn_crfsuite import CRF
from sklearn_crfsuite.metrics import flat_classification_report

# src/crf_ner.py - At the top

import os
import json
import pickle
import nltk
from pathlib import Path
from sklearn_crfsuite import CRF
from sklearn_crfsuite.metrics import flat_classification_report


class ClinicalCRFNER:
    def __init__(self, model_path='models/crf_model.pkl'):
        # FIX: Get the correct project root
        project_root = Path(__file__).resolve().parent.parent
        
        # Convert to absolute path
        if not os.path.isabs(model_path):
            model_path = project_root / model_path
        
        self.model_path = str(model_path)
        self.model = None
        self.label_encoder = None
        
        print(f"🔍 ClinicalCRFNER initialized")
        print(f"   model_path: {self.model_path}")
        print(f"   exists: {os.path.exists(self.model_path)}")


    def word2features(self, sent, i):
        """Extract features for a given word in a sentence."""
        word = sent[i][0]
        pos_tag = sent[i][1]

        features = {
            'bias': 1.0,
            'word.lower()': word.lower(),
            'word[-3:]': word[-3:],
            'word[-2:]': word[-2:],
            'word.isupper()': word.isupper(),
            'word.istitle()': word.istitle(),
            'word.isdigit()': word.isdigit(),
            'word.isalpha()': word.isalpha(),
            'pos_tag': pos_tag,
            'pos_tag[:2]': pos_tag[:2],
        }

        if i > 0:
            prev_word = sent[i - 1][0]
            prev_pos = sent[i - 1][1]
            features.update({
                '-1:word.lower()': prev_word.lower(),
                '-1:pos_tag': prev_pos,
                '-1:word.istitle()': prev_word.istitle(),
                '-1:word.isupper()': prev_word.isupper(),
            })
        else:
            features['BOS'] = True

        if i < len(sent) - 1:
            next_word = sent[i + 1][0]
            next_pos = sent[i + 1][1]
            features.update({
                '+1:word.lower()': next_word.lower(),
                '+1:pos_tag': next_pos,
                '+1:word.istitle()': next_word.istitle(),
                '+1:word.isupper()': next_word.isupper(),
            })
        else:
            features['EOS'] = True

        return features

    def sent2features(self, sent):
        return [self.word2features(sent, i) for i in range(len(sent))]

    def sent2labels(self, sent):
        return [label for token, pos, label in sent]

    def load_training_data(self, data_path='data/crf_training_data.json'):
        """Load prepared training data (see scripts/09_prepare_crf_data.py)."""
        # Fix: Handle relative paths
        if not os.path.isabs(data_path):
            project_root = Path(__file__).resolve().parent.parent
            data_path = project_root / data_path
        
        with open(data_path, 'r') as f:
            sentences = json.load(f)
        return sentences

    def train(self, X_train, y_train, c1=0.1, c2=0.01, max_iterations=100):
        """Train CRF model"""
        print("Training CRF model...")
        self.model = CRF(
            algorithm='lbfgs',
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
            verbose=True
        )
        self.model.fit(X_train, y_train)
        print("Training complete!")
        return self.model

    def predict(self, text):
        """Predict labels for input text"""
        if self.model is None:
            raise ValueError("Model not loaded. Please load or train the model first.")

        try:
            tokens = nltk.word_tokenize(text)
            pos_tags = nltk.pos_tag(tokens)
        except LookupError as e:
            # Handle missing NLTK data
            print(f"⚠️ NLTK data missing: {e}")
            print("🔧 Attempting to download required NLTK data...")
            try:
                nltk.download('punkt', quiet=False)
                nltk.download('averaged_perceptron_tagger', quiet=False)
                tokens = nltk.word_tokenize(text)
                pos_tags = nltk.pos_tag(tokens)
            except Exception as e2:
                print(f"❌ Failed to download NLTK data: {e2}")
                return {}

        sent = [(token, pos, 'O') for token, pos in pos_tags]
        X = [self.sent2features(sent)]
        
        try:
            y_pred = self.model.predict(X)[0]
        except Exception as e:
            print(f"❌ CRF prediction failed: {e}")
            return {}

        entities = {}
        current_entity = None
        current_text = []

        for token, label in zip(tokens, y_pred):
            if label.startswith('B-'):
                if current_entity:
                    entity_text = ' '.join(current_text)
                    entities.setdefault(current_entity, []).append(entity_text)
                    current_text = []
                current_entity = label[2:]
                current_text.append(token)
            elif label.startswith('I-') and current_entity == label[2:]:
                current_text.append(token)
            else:
                if current_entity:
                    entity_text = ' '.join(current_text)
                    entities.setdefault(current_entity, []).append(entity_text)
                    current_text = []
                    current_entity = None

        if current_entity and current_text:
            entity_text = ' '.join(current_text)
            entities.setdefault(current_entity, []).append(entity_text)

        return entities

    def evaluate(self, X_test, y_test):
        """Evaluate the model"""
        if self.model is None:
            raise ValueError("Model not loaded. Please load or train the model first.")

        y_pred = self.model.predict(X_test)

        all_labels = set()
        for y in y_test:
            all_labels.update(y)
        labels = [l for l in all_labels if l != 'O']

        report = flat_classification_report(
            y_test, y_pred,
            labels=labels if labels else None,
            digits=3
        )
        return report, y_pred

    def save_model(self, path=None):
        if path is None:
            path = self.model_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {path}")

    def load_model(self, path=None):
        if path is None:
            path = self.model_path
        
        # Fix: Handle relative paths
        if not os.path.isabs(path):
            project_root = Path(__file__).resolve().parent.parent
            path = project_root / path
            path = str(path)
        
        print(f"🔍 Loading CRF model from: {path}")
        print(f"🔍 Model exists: {os.path.exists(path)}")
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"CRF model not found at: {path}")
        
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        
        print(f"✅ Model loaded from {path}")
        print(f"✅ Model type: {type(self.model)}")


# alias so `from src.crf_ner import CRFNER` (used later in
# scripts/16_compare_baselines.py) also works without changing that file
CRFNER = ClinicalCRFNER