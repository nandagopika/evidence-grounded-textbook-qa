from textbookqa.textutils import (content_terms, extract_numbers, has_negation, normalize_text, split_sentences,
                                  stem, strip_citation_markers, tokenize)


def test_telugu_words_are_not_shredded():
    toks = tokenize("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?")
    assert toks == ["క్లౌడ్", "కంప్యూటింగ్", "అంటే", "ఏమిటి"]  # naive \w+ would split at vowel signs


def test_zero_width_joiners_removed_so_spellings_match():
    assert normalize_text("హైపర్\u200cవైజర్") == "హైపర్వైజర్"


def test_tokenize_numbers_and_acronyms():
    assert tokenize("IaaS 99.9% 1,000 t3.micro") == ["iaas", "99.9", "1000", "t3", "micro"]


def test_stemmer_conflates_related_forms():
    assert stem("virtualization") == stem("virtualized") == stem("virtualize")
    assert stem("scaling") == stem("scale")
    assert stem("scalability") == stem("scalable")
    assert stem("hypervisors") == stem("hypervisor")
    assert stem("iaas") == "iaas" and stem("99.9") == "99.9"


def test_content_terms_drop_stopwords_and_question_words():
    assert content_terms("What is the difference between scalability and elasticity?") == [stem("scalability"), stem("elasticity")]


def test_sentence_splitter_handles_abbreviations_and_lists():
    s = split_sentences("Cloud computing (e.g. AWS) is useful. It has 5 traits. 1. Rehost the app. Dr. Smith agreed.")
    assert s == ["Cloud computing (e.g. AWS) is useful.", "It has 5 traits.", "1. Rehost the app.", "Dr. Smith agreed."]
    assert split_sentences("") == []


def test_numbers_and_negation():
    assert extract_numbers("five parts, 99.99% and 52.6 minutes, 1,000 users") == {"5", "99.99", "52.6", "1000"}
    assert has_negation("It does not scale") and not has_negation("It scales")


def test_strip_citation_markers():
    assert strip_citation_markers("Clouds scale. [P1] More text [p. 3].") == "Clouds scale. More text ."
