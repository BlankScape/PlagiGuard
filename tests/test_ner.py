import pytest

from src.ner_extractor import (ModelUnavailableError, NERBackend, extract_entities, load_ner_backend,
                               normalize_key)
from src.preprocessing import segment

TEXT = ("Google released BERT in 2018. Dr. Jane Smith of Oxford University used ResNet-50 and NLP "
        "methods in London.")


def test_normalize_key():
    assert normalize_key("Dr. J. Smith", "PERSON") == "smith"
    assert normalize_key("Brown et al.", "PERSON") == "brown"
    assert normalize_key("The  Google Inc.", "ORG") == "google"
    assert normalize_key("in March 2018", "DATE") == "2018"
    assert normalize_key("ResNet-50", "TECH") == "resnet50"


def test_regex_fallback_is_labelled():
    b = NERBackend("regex fallback", True)
    labels = {e.label for e in extract_entities(segment(TEXT), b)}
    assert "TECH" in labels and "DATE" in labels and b.is_fallback


def test_spacy_backend():
    try:
        b = load_ner_backend(allow_fallback=False)
    except ModelUnavailableError:
        pytest.skip("no spaCy model installed")
    ents = extract_entities(segment(TEXT), b)
    labels = {e.label for e in ents}
    assert {"DATE", "TECH"} <= labels
    assert any(e.label in ("ORG", "PERSON", "GPE") for e in ents)


def test_missing_model_raises_unless_fallback_allowed():
    with pytest.raises(ModelUnavailableError):
        load_ner_backend(False, preference=("definitely_not_a_model",))
    b = load_ner_backend(True, preference=("definitely_not_a_model",))
    assert b.is_fallback and "FALLBACK" in b.message
