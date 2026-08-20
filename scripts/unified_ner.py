"""
Ensemble model combining all available trained NER models via
token-level majority voting.

Runs whichever of the rule-based tagger, CRF, and Random Forest models
are available (loading trained CRF/RF models from disk if present, and
always having the rule-based tagger as a guaranteed fallback since it
needs no training), tokenizes with NLTK for a consistent alignment
across all three, and at each token position takes the label that the
majority of available models agree on.

This is a genuine ensemble baseline for your comparison table: does
combining multiple weaker models beat any single one of them?
"""
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nltk
from src.ner_rule_based import RuleBasedNER


class UnifiedNER:
    def __init__(self, crf_path="models/crf_model.pkl",
                 advanced_crf_path="models/crf_advanced.pkl",
                 rf_path="models/random_forest_model.pkl"):
        self.rule_based = RuleBasedNER()  # always available, no training needed

        self.crf = None
        self.advanced_crf = None
        self.rf = None

        self._try_load_crf(crf_path, advanced_crf_path)
        self._try_load_rf(rf_path)

        available = ["rule_based"]
        if self.crf: available.append("crf")
        if self.advanced_crf: available.append("advanced_crf")
        if self.rf: available.append("random_forest")
        print(f"UnifiedNER loaded with: {', '.join(available)}")

    def _try_load_crf(self, crf_path, advanced_crf_path):
        try:
            from src.crf_ner import ClinicalCRFNER
            model = ClinicalCRFNER()
            model.load_model(crf_path)
            self.crf = model
        except Exception as e:
            print(f"  (CRF not available: {e})")

        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "crf_features", str(Path(__file__).resolve().parent.parent / "scripts" / "11_crf_with_features.py")
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            model = mod.AdvancedClinicalCRF()
            model.load_model(advanced_crf_path)
            self.advanced_crf = model
        except Exception as e:
            print(f"  (Advanced CRF not available: {e})")

    def _try_load_rf(self, rf_path):
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "rf_module", str(Path(__file__).resolve().parent.parent / "scripts" / "train_random_forest.py")
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            model = mod.RandomForestNER()
            model.load_model(rf_path)
            self.rf = model
        except Exception as e:
            print(f"  (Random Forest not available: {e})")

    def _rule_based_to_bio(self, text, tokens):
        """Convert the rule-based tagger's character-span entities into
        per-token BIO labels, aligned to the same NLTK tokens the other
        models use, so all models can be voted on at the same positions."""
        entities = self.rule_based.extract_entities(text)
        token_spans = []
        cursor = 0
        for tok in tokens:
            idx = text.find(tok, cursor)
            if idx == -1:
                token_spans.append((cursor, cursor))
                continue
            token_spans.append((idx, idx + len(tok)))
            cursor = idx + len(tok)

        labels = ["O"] * len(tokens)
        for e in entities:
            started = False
            for i, (ts, te) in enumerate(token_spans):
                if te <= e.start or ts >= e.end:
                    continue
                labels[i] = f"B-{e.label}" if not started else f"I-{e.label}"
                started = True
        return labels

    def _bio_to_entities(self, tokens, labels):
        entities = []
        current_label, current_tokens, current_start = None, [], None
        for i, (tok, label) in enumerate(zip(tokens, labels)):
            if label.startswith("B-"):
                if current_label:
                    entities.append({"text": " ".join(current_tokens), "label": current_label})
                current_label, current_tokens = label[2:], [tok]
            elif label.startswith("I-") and current_label == label[2:]:
                current_tokens.append(tok)
            else:
                if current_label:
                    entities.append({"text": " ".join(current_tokens), "label": current_label})
                current_label, current_tokens = None, []
        if current_label:
            entities.append({"text": " ".join(current_tokens), "label": current_label})
        return entities

    def extract_entities(self, text):
        tokens = nltk.word_tokenize(text)
        if not tokens:
            return []

        all_predictions = []

        all_predictions.append(self._rule_based_to_bio(text, tokens))

        for model, name in [(self.crf, "crf"), (self.advanced_crf, "advanced_crf"), (self.rf, "rf")]:
            if model is None:
                continue
            try:
                pos_tags = nltk.pos_tag(tokens)
                sent = [(tok, pos, "O") for tok, pos in pos_tags]
                if hasattr(model, "token_features"):  # RandomForestNER
                    X = [model.token_features(sent, i) for i in range(len(sent))]
                    X_vec = model.vectorizer.transform(X)
                    preds = model.model.predict(X_vec)
                else:  # CRF-style
                    X = [model.sent2features(sent)]
                    preds = model.model.predict(X)[0]
                all_predictions.append(list(preds))
            except Exception as e:
                print(f"  ({name} prediction failed, skipping: {e})")

        # token-level majority vote across all models that produced a prediction
        voted_labels = []
        for i in range(len(tokens)):
            votes = Counter(pred[i] for pred in all_predictions if i < len(pred))
            voted_labels.append(votes.most_common(1)[0][0])

        return self._bio_to_entities(tokens, voted_labels)


if __name__ == "__main__":
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)

    ner = UnifiedNER()
    test_text = "Patient was prescribed Metformin 500mg twice daily for diabetes"
    print(f"\nText: {test_text}")
    print(f"Entities: {ner.extract_entities(test_text)}")