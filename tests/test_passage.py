from app.services.retrieval import best_passage

ARTICLE = (
    "The Great Wall of China is a series of fortifications built across northern China to defend against nomadic groups.\n"
    "== Visibility from space ==\n"
    "A common misconception is that the wall is visible from the Moon with the naked eye. "
    "In reality it is not visible to the naked eye from the Moon, and is barely visible from low Earth orbit."
)


def test_picks_the_paragraph_that_answers_the_claim():
    claim = "The Great Wall of China is visible from the Moon with the naked eye."
    passage = best_passage(ARTICLE, claim, title="Great Wall of China")
    assert "Moon" in passage


def test_returns_empty_when_nothing_matches():
    assert best_passage(ARTICLE, "Bananas contain potassium.", title="Great Wall of China") == ""


def _search_payload():
    return {"query": {"pages": {"1": {
        "title": "Great Wall of China", "fullurl": "https://en.wikipedia.org/wiki/Great_Wall_of_China",
        "index": 1, "extract": "The Great Wall of China is a series of fortifications.",
    }}}}


def test_search_wikipedia_keeps_the_lead_and_adds_the_matching_paragraph(monkeypatch):
    from app.services import retrieval

    calls = []

    def fake_fetch(url, data=None, headers=None):
        calls.append(url)
        if "generator=search" in url:
            return _search_payload()
        return {"query": {"pages": {"1": {"extract": ARTICLE}}}}

    monkeypatch.setattr(retrieval, "_fetch_json", fake_fetch)
    hits = retrieval.search_wikipedia("The Great Wall of China is visible from the Moon with the naked eye.")
    assert len(calls) == 2
    assert hits[0]["snippet"].startswith("The Great Wall of China is a series of fortifications.")  # lead kept
    assert "Moon" in hits[0]["snippet"]  # matching passage added


def test_failed_full_text_fetch_keeps_the_lead_paragraph(monkeypatch):
    from app.services import retrieval

    def fake_fetch(url, data=None, headers=None):
        if "generator=search" in url:
            return _search_payload()
        raise TimeoutError("wikipedia is slow")

    monkeypatch.setattr(retrieval, "_fetch_json", fake_fetch)
    hits = retrieval.search_wikipedia("The Great Wall of China is visible from the Moon.")
    assert hits[0]["snippet"] == "The Great Wall of China is a series of fortifications."
