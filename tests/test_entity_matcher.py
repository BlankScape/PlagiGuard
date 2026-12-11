from src.entity_matcher import match_entities
from src.ner_extractor import Entity, normalize_key


def E(text, label, ctx, idx=0):
    return Entity(text, normalize_key(text, label), label, idx, ctx, label == "DATE")


def test_identical_high_unrelated_low():
    a = [E("Google", "ORG", "Google built the Transformer model for translation tasks"),
         E("Vaswani", "PERSON", "Vaswani proposed attention for translation tasks"),
         E("2017", "DATE", "In 2017 the Transformer model for translation appeared")]
    same = match_entities(a, list(a))
    other = [E("Mars", "GPE", "Rovers explored Mars craters"), E("NASA", "ORG", "NASA funded the rover mission")]
    diff = match_entities(a, other)
    assert same.score > 0.6 and diff.score == 0.0 and diff.n_common == 0


def test_shared_entity_in_unrelated_context_scores_lower():
    a = [E("Google", "ORG", "Google trains language models on enormous corpora"),
         E("Paris", "GPE", "Conference held in Paris during spring")]
    supported = [E("Google", "ORG", "Google trains language models on large corpora"),
                 E("Paris", "GPE", "Conference held in Paris during summer")]
    unsupported = [E("Google", "ORG", "Cats sleep nearly sixteen hours daily"),
                   E("Paris", "GPE", "Bakeries open before sunrise everywhere")]
    assert match_entities(a, supported).score > match_entities(a, unsupported).score


def test_generic_entities_ignored():
    a = [E("2020", "DATE", "In 2020 things happened"), E("IEEE", "ORG", "IEEE journal")]
    r = match_entities(a, list(a))
    assert r.n_unique_a == 1 and r.n_common == 1


def test_no_entities_unavailable():
    r = match_entities([], [E("Google", "ORG", "x")])
    assert not r.available and r.score == 0.0
