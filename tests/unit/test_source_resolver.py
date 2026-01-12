"""Unit tests for OpenAlex source resolution."""

from phase1_data_harvesting.source_resolver import resolve_source_id


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_resolve_source_id_prefers_conference(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        payload = {
            "results": [
                {"id": "S123", "display_name": "CHI Conference", "type": "conference"},
                {"id": "S999", "display_name": "CHI Journal", "type": "journal"},
            ]
        }
        return _FakeResponse(payload)

    monkeypatch.setattr("phase1_data_harvesting.source_resolver.requests.get", fake_get)

    venue_config = {
        "full_name": "ACM Conference on Human Factors in Computing Systems",
        "acronym": "CHI",
        "search_queries": ["CHI Conference"],
    }
    resolved = resolve_source_id(venue_config, headers={"User-Agent": "test"})
    assert resolved == "S123"
