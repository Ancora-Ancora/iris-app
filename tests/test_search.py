from iris.mock_backend.search import search


def test_page_found_whatever_the_case():
    pages = search("RISOTTO")
    assert pages
    assert "Risotto" in pages[0]["title"]
    assert pages[0]["url"].startswith("https://example.com/")
    assert set(pages[0]) == {"title", "url", "text"}


def test_deterministic():
    assert search("treno Milano") == search("treno Milano")


def test_no_match_or_no_long_word():
    assert search("zzzz") == []
    assert search("di") == []
    assert search("") == []


def test_more_matching_words_rank_first():
    pages = search("library orari treno")
    assert len(pages) >= 2
    assert "treno" in (pages[0]["title"] + pages[0]["text"]).casefold() or "train" in (
        pages[0]["title"] + pages[0]["text"]
    ).casefold()
    both = search("milano roma")
    assert both[0]["title"] == search("milano roma treno")[0]["title"]


def test_results_are_copies():
    first = search("risotto")
    first[0]["title"] = "changed"
    first.clear()
    assert "Risotto" in search("risotto")[0]["title"]
