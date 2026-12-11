from src.preprocessing import clean_text, make_chunks, segment, split_references, strip_citation_markers


def test_split_references():
    text = "Body text " * 20 + "\n\nReferences\n[1] A. Author, Title here, 2020."
    body, refs = split_references(text)
    assert "Author" in refs and "References" not in body


def test_no_reference_section():
    body, refs = split_references("Just some body text " * 10)
    assert refs == ""


def test_sentences_abbreviations_and_offsets():
    text = "Smith et al. (2020) showed this. Dr. Lee agreed [3]. Fig. 2 shows J. K. Rowling's data.\n\nNew paragraph here."
    s = segment(text)
    assert len(s) == 4
    assert s[-1].para_idx == 1
    for x in s:
        assert text[x.start:x.end].split() == x.text.split()


def test_chunks_and_stripping():
    s = segment("First sentence is here. Second sentence is here [1]. Third sentence is here (Lee, 2020).")
    ch = make_chunks(s, 2)
    assert ch and "[1]" not in ch[0].text and "2020" not in ch[-1].text
    assert strip_citation_markers("see [1, 2] and (Lee, 2020)") == "see and"


def test_clean_text_dehyphenates():
    assert "detection" in clean_text("plagiarism detec-\ntion works")
