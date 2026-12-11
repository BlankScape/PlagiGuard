from src.citation_extractor import _expand_numeric, extract_citations, parse_references
from src.citation_matcher import match_citations
from src.preprocessing import clean_text, segment, split_references
from tests.helpers import PARAPHRASE, SOURCE, UNRELATED


def cits(text):
    body, refs = split_references(clean_text(text))
    return extract_citations(body, segment(body), refs)


def test_numeric_expansion():
    assert _expand_numeric("[1, 3-5]") == [1, 3, 4, 5]
    assert _expand_numeric("[7–9]") == [7, 8, 9]


def test_author_year_and_narrative():
    text = ("Prior work (Smith and Jones, 2019; Lee et al., 2021a) is extensive and well known to all readers. "
            "Brown et al. (2020) disagree with that view in many ways.\n\nReferences\n"
            "Smith, J., & Jones, K. (2019). A study of things. Journal. https://doi.org/10.1000/xyz123\n"
            "Lee, A., Wu, B. (2021). Another study of things. Journal.")
    d = cits(text)
    names = " ".join(c.display for c in d.citations)
    assert "Smith" in names and "Lee" in names and "Brown" in names
    assert d.has_reference_list and d.dois == ["10.1000/xyz123"]


def test_reference_entries_and_doi():
    refs = parse_references('[1] A. Vaswani and N. Shazeer, "Attention is all you need," NeurIPS, 2017.\n'
                            '[2] J. Devlin, "BERT: pre-training of deep bidirectional transformers," 2019, '
                            'doi:10.18653/v1/N19-1423.')
    assert [r.number for r in refs] == [1, 2]
    assert refs[1].doi.startswith("10.18653") and refs[0].first_author == "Vaswani"


def test_identity_comes_from_references_not_numbers():
    ra, rb, rc = cits(SOURCE), cits(PARAPHRASE), cits(UNRELATED)
    m = match_citations(ra, rb)
    # the paraphrase numbers its references differently; identity must come from DOI/title/author-year
    assert m.available and m.n_shared_sources == 3 and m.lccs_score == 1.0 and not m.heuristic_only
    assert {s.basis for s in m.shared_sources} <= {"strong", "metadata"}
    assert match_citations(ra, rc).score == 0.0


def test_reordered_citations_lower_lccs():
    refs = ('\n\nReferences\n[1] A. Alpha, "First paper title here", 2001.\n[2] B. Beta, "Second paper title '
            'here", 2002.\n[3] C. Gamma, "Third paper title here", 2003.\n[4] D. Delta, "Fourth paper title '
            'here", 2004.')
    a = "Intro text goes first [1]. More text follows [2]. Then comes more [3]. And the end [4]." + refs
    b = "Intro text goes first [4]. More text follows [3]. Then comes more [2]. And the end [1]." + refs
    m = match_citations(cits(a), cits(b))
    assert m.n_shared_sources == 4 and m.lccs_len == 1 and m.lccs_score < 0.5


def test_bare_numbers_are_heuristic_only():
    a = "Claim one is made here [1]. Claim two is made here [2]. Claim three is made here [3]."
    m = match_citations(cits(a), cits(a))
    assert m.heuristic_only and m.available
    assert any("HEURISTIC" in w for w in m.warnings)


def test_bare_numbers_do_not_match_resolved_ones():
    bare = cits("Claim one is made here [1]. Claim two is made here [2]. Claim three is made here [3].")
    assert match_citations(bare, cits(SOURCE)).n_shared_sources == 0


def test_missing_citations_unavailable_not_zero():
    m = match_citations(cits("No citations in this text at all, just words."), cits(SOURCE))
    assert not m.available and "unavailable" in m.note


def test_malformed_and_missing_reference_entries():
    d = cits("Odd marker [] and [1,] and [99] appear here. Text continues here.\n\nReferences\nnothing parseable")
    assert d.unresolved >= 1
