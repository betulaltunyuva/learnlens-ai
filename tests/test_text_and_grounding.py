from learnlens.grounding import REFUSAL_MESSAGE, is_refusal_answer, references_hidden_visual
from learnlens.text_utils import (
    as_string_list,
    create_file_signature,
    normalize_citation_text,
    normalize_for_matching,
    normalize_topic_key,
    split_text,
)


def test_split_text_overlaps_and_covers_whole_text():
    text = "".join(chr(ord("a") + i % 26) for i in range(2500))
    chunks = split_text(text, chunk_size=1000, overlap=200)
    assert [len(c) for c in chunks] == [1000, 1000, 900]
    assert chunks[0][-200:] == chunks[1][:200]
    assert chunks[-1].endswith(text[-50:])


def test_split_text_skips_blank_input():
    assert split_text("   ") == []


def test_file_signature_depends_on_name_and_content():
    a = create_file_signature([("a.pdf", b"x")])
    assert a == create_file_signature([("a.pdf", b"x")])
    assert a != create_file_signature([("b.pdf", b"x")])
    assert a != create_file_signature([("a.pdf", b"y")])


def test_normalize_for_matching_folds_turkish_case_markdown_and_punctuation():
    assert normalize_for_matching("**Bu bilgi BULUNAMADI.**") == "bu bilgi bulunamadi"
    assert normalize_for_matching("İSTANBUL'da ışık") == "istanbul da isik"


def test_refusal_detection_handles_formatting_variants():
    assert is_refusal_answer(REFUSAL_MESSAGE)
    assert is_refusal_answer("> **BU BİLGİ YÜKLENEN DERS MATERYALLERİNDE BULUNAMADI.**")
    assert is_refusal_answer("This is not found in the uploaded material.")
    assert not is_refusal_answer("k-means minimizes the SSE [deck.pptx, Slide 7].")


def test_hidden_visual_references_are_detected():
    assert references_hidden_visual("Şekildeki grafiğe göre hangisi doğrudur?")
    assert references_hidden_visual("According to the figure, which cluster is largest?")
    assert not references_hidden_visual("What does k-means minimize?")


def test_topic_and_citation_normalization():
    assert normalize_topic_key("  K-Means   Clustering ") == "k-means clustering"
    assert normalize_citation_text("[Deck.pptx,Slide 7]") == "deck.pptx, slide 7"


def test_as_string_list_dedupes_and_limits():
    assert as_string_list("a, b, a, c", limit=2) == ["a", "b"]
    assert as_string_list(["x", " ", "x", "y"]) == ["x", "y"]
    assert as_string_list(None) == []
