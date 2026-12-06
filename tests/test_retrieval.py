import app.graph.nodes as nodes
from app.schemas.models import Claim
from app.services import retrieval

SAMPLE = {
    "query": {
        "pages": {
            "20": {"title": "B", "index": 2, "extract": "Second page.",
                   "fullurl": "https://en.wikipedia.org/wiki/B"},
            "10": {"title": "A", "index": 1, "extract": "First page.",
                   "fullurl": "https://en.wikipedia.org/wiki/A"},
            "30": {"title": "Empty", "index": 3, "extract": "",
                   "fullurl": "https://en.wikipedia.org/wiki/Empty"},
        }
    }
}


def test_parse_orders_by_index_and_skips_pages_without_text():
    results = retrieval.parse_search_response(SAMPLE)
    assert [r["title"] for r in results] == ["A", "B"]
    assert results[0]["url"] == "https://en.wikipedia.org/wiki/A"


def test_parse_handles_empty_or_odd_responses():
    assert retrieval.parse_search_response({}) == []
    assert retrieval.parse_search_response({"query": {}}) == []


def test_retrieve_evidence_links_hits_to_claim_ids_and_skips_uncheckable():
    checkable = Claim(text="Paris is the capital of France")
    opinion = Claim(text="Paris is lovely", checkable=False)

    def fake_search(query):
        return [{"title": "Paris", "url": "https://en.wikipedia.org/wiki/Paris", "snippet": "Paris is a city."}]

    evidence = retrieval.retrieve_evidence([checkable, opinion], search=fake_search)
    assert len(evidence) == 1
    assert evidence[0].claim_id == checkable.id
    assert evidence[0].domain == "en.wikipedia.org"
    assert evidence[0].quality == retrieval.WIKIPEDIA_QUALITY


def test_a_failing_search_gives_no_evidence_and_does_not_crash():
    def boom(query):
        raise RuntimeError("network down")

    assert retrieval.retrieve_evidence([Claim(text="anything")], search=boom) == []


def test_retrieval_caps_the_number_of_claims():
    calls = []

    def fake_search(query):
        calls.append(query)
        return []

    claims = [Claim(text=f"claim {i}") for i in range(20)]
    retrieval.retrieve_evidence(claims, search=fake_search)
    assert len(calls) == retrieval.MAX_CLAIMS


def test_retrieval_node_never_raises(monkeypatch):
    def boom(claims):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(nodes, "retrieve_evidence", boom)
    assert nodes.retrieval_node({"claims": [Claim(text="x")]}) == {"evidence": []}
