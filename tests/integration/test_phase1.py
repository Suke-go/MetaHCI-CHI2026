"""Integration test for Phase 1 pipeline (offline)."""

import json

from phase1_data_harvesting.paper_fetcher import fetch_papers
from phase1_data_harvesting.source_resolver import resolve_source_ids
from phase1_data_harvesting.text_reconstructor import reconstruct_texts


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_phase1_pipeline_chi(monkeypatch, tmp_path):
    def fake_get(url, params=None, headers=None, timeout=None):
        if "sources" in url:
            payload = {
                "results": [
                    {"id": "S123", "display_name": "CHI Conference", "type": "conference"}
                ]
            }
            return _FakeResponse(payload)
        payload = {
            "results": [
                {
                    "id": "W1",
                    "display_name": "Sample Paper",
                    "publication_year": 2021,
                    "abstract_inverted_index": {"Sample": [0], "Paper": [1]},
                    "authorships": [],
                    "concepts": [],
                    "primary_location": {"source": {"display_name": "CHI", "id": "S123"}},
                    "host_venue": {"display_name": "CHI"},
                    "open_access": {"oa_status": "closed", "is_oa": False},
                }
            ],
            "meta": {"next_cursor": None, "count": 1},
        }
        return _FakeResponse(payload)

    monkeypatch.setattr("phase1_data_harvesting.source_resolver.requests.get", fake_get)
    monkeypatch.setattr("phase1_data_harvesting.paper_fetcher.requests.get", fake_get)

    config = {
        "venues": {
            "chi": {
                "full_name": "ACM Conference on Human Factors in Computing Systems",
                "acronym": "CHI",
                "search_queries": ["CHI Conference"],
            }
        }
    }
    source_ids = resolve_source_ids(config, cache=False, cache_path=tmp_path / "source_ids.json")
    papers = fetch_papers(
        source_ids=source_ids,
        venues=["chi"],
        start_year=2021,
        end_year=2021,
        output_dir=tmp_path / "raw",
        cache=False,
        headers={"User-Agent": "test"},
        delay=0.0,
    )
    reconstructed = reconstruct_texts(papers)
    assert reconstructed[0]["abstract"] == "Sample Paper"

    output_file = tmp_path / "raw" / "papers_chi_2021-2021.jsonl"
    assert output_file.exists()
    content = [json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines()]
    assert content[0]["id"] == "W1"
