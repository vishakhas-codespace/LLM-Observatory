from app.services.metrics import record_tokens, timed_node


def test_timed_node_records_tokens_and_latency():
    def fake(state):
        record_tokens(7)
        return {"x": 1}

    out = timed_node("fake", fake)({})
    assert out["x"] == 1
    assert out["metrics"]["fake"]["tokens"] == 7
    assert out["metrics"]["fake"]["latency_s"] >= 0
