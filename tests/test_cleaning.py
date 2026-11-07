"""Tests for textprep.cleaning: each test checks one small, clearly defined behaviour."""

from textprep import cleaning


def test_strip_html_removes_tags_and_decodes_entities():
    assert cleaning.strip_html("Great!<br /><br />Tom &amp; Jerry") == "Great! Tom & Jerry"


def test_strip_html_keeps_words_apart():
    # A tag between two words must become a space, not glue the words together.
    assert "end Start" in cleaning.strip_html("the end<br />Start again")


def test_strip_html_leaves_plain_text_unchanged():
    text = "No markup here, just text."
    assert cleaning.strip_html(text) == text


def test_regex_version_does_not_decode_entities():
    # This is the weakness notebook 01 demonstrates.
    assert "&amp;" in cleaning.strip_html_regex("Tom &amp; Jerry")


def test_normalize_unicode_ligature_and_fullwidth():
    assert cleaning.normalize_unicode("ﬁlm") == "film"          # "ﬁ" ligature
    assert cleaning.normalize_unicode("ＡＢ") == "AB"        # full-width letters


def test_normalize_unicode_combines_accents():
    decomposed = "é"                                           # e + combining accent
    assert cleaning.normalize_unicode(decomposed, "NFC") == "é"  # é as one character


def test_remove_accents():
    assert cleaning.remove_accents("café naïve") == "cafe naive"


def test_typographic_quotes():
    assert cleaning.replace_typographic_quotes("“Hi” – it’s") == "\"Hi\" - it's"


def test_replace_urls_and_emails():
    text = "Visit https://example.com or www.imdb.com, mail me@test.de"
    cleaned = cleaning.replace_emails(cleaning.replace_urls(text))
    assert "http" not in cleaned and "www" not in cleaned and "@" not in cleaned


def test_normalize_whitespace():
    assert cleaning.normalize_whitespace("  a \n\n b\t c ") == "a b c"


def test_clean_text_full_chain():
    raw = "“Great” film!<br /><br />See www.imdb.com &amp; enjoy"
    assert cleaning.clean_text(raw) == '"Great" film! See & enjoy'


def test_clean_text_handles_none():
    assert cleaning.clean_text(None) == ""


def test_correct_spelling_fixes_typo_but_keeps_known_words():
    assert cleaning.correct_spelling(["an", "awsome", "film"]) == ["an", "awesome", "film"]


def test_detect_language():
    assert cleaning.detect_language("This is a really wonderful movie with great actors.") == "en"
    assert cleaning.detect_language("Das ist ein wirklich wunderbarer Film mit tollen Schauspielern.") == "de"
    assert cleaning.detect_language("") == "unknown"
