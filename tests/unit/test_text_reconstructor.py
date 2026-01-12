"""Unit tests for abstract reconstruction."""

from phase1_data_harvesting.text_reconstructor import rebuild_openalex_abstract, reconstruct_texts


def test_rebuild_openalex_abstract():
    abstract_index = {
        "HCI": [0, 5],
        "research": [1],
        "methodology": [2, 6],
        "evaluation": [3],
        "results": [4],
    }
    rebuilt = rebuild_openalex_abstract(abstract_index)
    assert rebuilt == "HCI research methodology evaluation results HCI methodology"


def test_reconstruct_texts_fills_missing():
    papers = [
        {"id": "A1", "abstract": None, "abstract_inverted_index": {"Test": [0]}},
        {"id": "A2", "abstract": "Already there"},
    ]
    reconstructed = reconstruct_texts(papers)
    assert reconstructed[0]["abstract"] == "Test"
    assert reconstructed[1]["abstract"] == "Already there"
