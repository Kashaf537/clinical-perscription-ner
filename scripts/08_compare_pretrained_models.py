"""
Run this yourself (needs internet access to Hugging Face, which isn't
available in the sandbox this was written in).

Compares two free, pretrained clinical NER models against your own
rule-based tagger on the same MTSamples text, so you can see directly
whether they're worth using as either (a) a much stronger bootstrap
tagger, or (b) an actual baseline model in your comparison table.

Install first:
    pip install spacy transformers torch
    pip install https://huggingface.co/kormilitzin/en_core_med7_lg/resolve/main/en_core_med7_lg-any-py3-none-any.whl
"""
import pandas as pd
from src.ner_rule_based import RuleBasedNER

SAMPLE_TEXT = (
    "Patient was started on Amoxicillin 500 mg twice daily for 7 days. "
    "She denies nausea or vomiting. Prednisone 40 mg was tapered over 4 weeks."
)


def run_your_tagger(text):
    ner = RuleBasedNER()
    print("=== Your rule-based tagger ===")
    for e in ner.extract_entities(text):
        print(f"  {e.label:12s} | {e.text}")


def run_med7(text):
    import spacy
    print("\n=== Med7 (en_core_med7_lg, trained on MIMIC-III) ===")
    nlp = spacy.load("en_core_med7_lg")
    doc = nlp(text)
    for ent in doc.ents:
        print(f"  {ent.label_.upper():12s} | {ent.text}")


def run_posos_clinicalner(text):
    from transformers import pipeline
    print("\n=== Posos/ClinicalNER (XLM-R fine-tuned on n2c2) ===")
    pipe = pipeline("token-classification", model="Posos/ClinicalNER", aggregation_strategy="simple")
    results = pipe(text)
    for r in results:
        print(f"  {r['entity_group']:12s} | {r['word']}  (confidence: {r['score']:.2f})")


if __name__ == "__main__":
    run_your_tagger(SAMPLE_TEXT)
    try:
        run_med7(SAMPLE_TEXT)
    except Exception as e:
        print(f"\nMed7 not installed or failed: {e}")
    try:
        run_posos_clinicalner(SAMPLE_TEXT)
    except Exception as e:
        print(f"\nPosos/ClinicalNER not installed or failed: {e}")
