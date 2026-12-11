import pytest

from src.ner_extractor import ModelUnavailableError
from src.preprocessing import clean_text, segment, split_references
from src.semantic_matcher import SemanticBackend, highlight_pair, load_semantic_backend, match_passages
from tests.helpers import PARAPHRASE, SOURCE, UNRELATED, fake_encoder


def sents(t):
    return segment(split_references(clean_text(t))[0])


def run(a, b, backend):
    return match_passages(sents(a), sents(b), backend, chunk_sentences=1, pair_threshold=0.6)


def test_encoder_backend_finds_paraphrase_and_not_unrelated():
    be = SemanticBackend("test double", False, encoder=fake_encoder)
    para, unrel = run(SOURCE, PARAPHRASE, be), run(SOURCE, UNRELATED, be)
    assert para.available and para.n_related_pairs >= 2 and para.score > unrel.score
    assert all(0 <= p.similarity <= 1.0001 for p in para.pairs)


def test_identical_text_is_lexical_with_score_near_one():
    be = SemanticBackend("test double", False, encoder=fake_encoder)
    r = run(SOURCE, SOURCE, be)
    assert r.score > 0.9 and r.n_lexical >= 1 and r.n_semantic == 0


def test_tfidf_fallback_is_labelled_and_works():
    be = SemanticBackend("TF-IDF cosine FALLBACK (NOT Sentence-BERT)", True)
    r = match_passages(sents(SOURCE), sents(SOURCE), be)
    assert r.is_fallback and "FALLBACK" in r.backend and r.score > 0.5


def test_missing_sbert_never_silently_falls_back():
    bad = "sentence-transformers/this-model-does-not-exist-xyz"
    with pytest.raises(ModelUnavailableError):
        load_semantic_backend(bad, allow_fallback=False)
    be = load_semantic_backend(bad, allow_fallback=True)
    assert be.is_fallback and "NOT Sentence-BERT" in be.name


def test_empty_input_unavailable():
    be = SemanticBackend("test double", False, encoder=fake_encoder)
    assert not match_passages([], sents(SOURCE), be).available


def test_highlight_escapes_html():
    a, b = highlight_pair("The <script>transformer</script> model", "A transformer model")
    assert "<script>" not in a and "<mark>transformer</mark>" in a and "<mark>transformer</mark>" in b


def test_sbert_real_model_if_available():
    try:
        be = load_semantic_backend(allow_fallback=False)
    except ModelUnavailableError:
        pytest.skip("Sentence-BERT model not available (needs internet on first run)")
    close = match_passages(sents(SOURCE), sents(PARAPHRASE), be, chunk_sentences=1)
    far = match_passages(sents(SOURCE), sents(UNRELATED), be, chunk_sentences=1)
    assert not close.is_fallback and close.score > far.score
