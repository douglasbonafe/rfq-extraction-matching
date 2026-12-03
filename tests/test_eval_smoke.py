import json

from rfqmatch.evaluate import run_eval
from rfqmatch.generate import generate


def test_generator_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, n_docs=12)
    generate(b, n_docs=12)
    assert (a / "gold.jsonl").read_text() == (b / "gold.jsonl").read_text()
    assert (a / "catalog.csv").read_text() == (b / "catalog.csv").read_text()
    assert (a / "rfqs" / "rfq_003.txt").exists() or (a / "rfqs" / "rfq_003.pdf").exists()


def test_generated_data_has_expected_shape(tmp_path):
    stats = generate(tmp_path, n_docs=30)
    assert stats["skus"] == 500
    assert 0.04 < stats["no_match"] / stats["items"] < 0.2
    rows = [json.loads(x) for x in (tmp_path / "gold.jsonl").read_text().splitlines()]
    assert {r["format"] for r in rows} >= {"pdf", "email_list"}


def test_eval_runs_end_to_end_and_writes_outputs(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    generate(data, n_docs=24)
    report = run_eval(data, out)
    assert "## Headline (test split)" in report
    assert "Accuracy vs automation" in report and "Alias learning" in report
    queue = json.loads((out / "review_queue_test.json").read_text())
    assert all({"source_snippet", "candidates", "confidence"} <= set(q) for q in queue)
    assert (out / "review_queue_test.csv").exists()
