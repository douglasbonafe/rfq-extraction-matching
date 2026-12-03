"""LLM guards, tested offline with a fake client (no network, no key)."""
import json
from types import SimpleNamespace

from rfqmatch.extract import LineItem
from rfqmatch.llm import LLMExtractor, LLMReranker
from rfqmatch.match import Matcher


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        text = self.replies.pop(0)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


def _ambiguous(small_catalog):
    m = Matcher(small_catalog)
    return m, m.match(LineItem(1, 5, "EA", "ball valve 1in NPT", []), None)


def test_rerank_answer_outside_candidates_is_rejected(small_catalog):
    m, r = _ambiguous(small_catalog)
    before = (r.prediction, r.confidence)
    client = FakeClient([json.dumps({"choice": "SKU-999", "reason": "looks right"})])
    out = LLMReranker(client, threshold=0.8).review(r, m.by_sku)
    assert (out.prediction, out.confidence) == before
    assert "rejected" in out.llm_note


def test_rerank_agreement_lifts_confidence_to_threshold(small_catalog):
    m, r = _ambiguous(small_catalog)
    client = FakeClient([json.dumps({"choice": r.prediction, "reason": "size and type agree"})])
    out = LLMReranker(client, threshold=0.8).review(r, m.by_sku)
    assert out.confidence == 0.8 and out.llm_note.startswith("LLM agrees")


def test_invalid_json_gets_one_repair_retry(small_catalog):
    m, r = _ambiguous(small_catalog)
    client = FakeClient(["not json", json.dumps({"choice": "NO_MATCH", "reason": "material not stated"})])
    out = LLMReranker(client, threshold=0.8).review(r, m.by_sku)
    assert len(client.calls) == 2
    assert out.llm_note.startswith("LLM suggests NO_MATCH")
    assert out.confidence < 0.8


def test_extractor_drops_items_not_present_in_document():
    doc = "Please quote 10 pcs HB-0616-24-S6 hex bolt 3/8-16 x 1-1/2 316SS."
    reply = {"items": [
        {"qty": 10, "uom": "EA", "part_number": "HB-0616-24-S6", "description": "hex bolt 3/8-16 x 1-1/2 316SS",
         "source_line": doc},
        {"qty": 99, "uom": "EA", "part_number": None, "description": "titanium flange 6 inch class 300",
         "source_line": "invented"}]}
    items = LLMExtractor(FakeClient([json.dumps(reply)])).extract(doc)
    assert [(i.qty, i.pn_tokens) for i in items] == [(10, ["HB-0616-24-S6"])]


def test_extractor_falls_back_to_parser_when_output_stays_invalid():
    doc = "Please quote 10 pcs of 1in brass ball valve threaded."
    items = LLMExtractor(FakeClient(["{}", "{\"items\": [{\"qty\": 0}]}"]))(doc)
    assert [(i.qty, i.raw_text) for i in items] == [(10, "1in brass ball valve threaded")]
