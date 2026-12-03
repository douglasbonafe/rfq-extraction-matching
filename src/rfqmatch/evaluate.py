"""Eval harness: extraction P/R, top-1 match accuracy, NO_MATCH detection,
accuracy-vs-automation tradeoff, ablation, and alias learning.

Split: documents are shuffled with a fixed seed and cut 50/50 into dev and test.
All thresholds are chosen on dev and then reported on test.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from .catalog import load_catalog
from .extract import LineItem, detect_customer, parse_line_items, read_document
from .match import NO_MATCH, AliasStore, Flags, Matcher, MatchResult, review_row, route

SPLIT_SEED = 7
THRESHOLD_GRID = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
NO_MATCH_GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
TARGET_PRECISION = 0.98


@dataclass
class DocRun:
    doc_id: str
    customer: str | None
    gold: list[dict]
    results: list[MatchResult]
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (pred idx, gold idx)


def load_gold(data_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (data_dir / "gold.jsonl").read_text().splitlines() if line.strip()]


def split_docs(gold: list[dict]) -> tuple[list[dict], list[dict]]:
    docs = sorted(gold, key=lambda d: d["doc_id"])
    random.Random(SPLIT_SEED).shuffle(docs)
    half = len(docs) // 2
    return docs[:half], docs[half:]


def pair_items(pred: list[LineItem], gold: list[dict]) -> list[tuple[int, int]]:
    """Greedy one-to-one pairing: same quantity and similar text."""
    scored = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if p.qty != g["qty"]:
                continue
            s = fuzz.token_set_ratio(p.raw_text.lower(), g["raw_text"].lower())
            if s >= 70:
                scored.append((s, i, j))
    used_p, used_g, pairs = set(), set(), []
    for s, i, j in sorted(scored, reverse=True):
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j))
    return pairs


class Pipeline:
    def __init__(self, data_dir: Path, flags: Flags | None = None, aliases: AliasStore | None = None):
        self.data_dir = data_dir
        self.catalog = load_catalog(data_dir / "catalog.csv")
        self.customers = json.loads((data_dir / "customers.json").read_text())
        self.matcher = Matcher(self.catalog, flags, aliases)
        self._text_cache: dict[str, str] = {}

    def text(self, rel: str) -> str:
        if rel not in self._text_cache:
            self._text_cache[rel] = read_document(self.data_dir / rel)
        return self._text_cache[rel]

    def run_doc(self, doc: dict, no_match_below: float, extractor=None) -> DocRun:
        text = self.text(doc["file"])
        customer = detect_customer(text, self.customers)
        items = extractor(text) if extractor else parse_line_items(text)
        results = [self.matcher.match(it, customer, no_match_below) for it in items]
        run = DocRun(doc["doc_id"], customer, doc["items"], results)
        run.pairs = pair_items(items, doc["items"])
        return run

    def run(self, docs: list[dict], no_match_below: float, extractor=None) -> list[DocRun]:
        return [self.run_doc(d, no_match_below, extractor) for d in docs]


# ------------------------------------------------------------------------------ metrics

def metrics(runs: list[DocRun], threshold: float) -> dict:
    n_pred = sum(len(r.results) for r in runs)
    n_gold = sum(len(r.gold) for r in runs)
    n_pair = sum(len(r.pairs) for r in runs)
    correct_pairs = 0
    nm_tp = nm_fp = nm_fn = 0
    recall5_hit = recall5_n = 0
    auto = auto_correct = 0
    for r in runs:
        gold_of = {i: r.gold[j] for i, j in r.pairs}
        for i, res in enumerate(r.results):
            g = gold_of.get(i)
            label = g["sku"] if g else None  # None = spurious extraction
            ok = label is not None and res.prediction == label
            if g:
                correct_pairs += ok
                if label == NO_MATCH and res.prediction == NO_MATCH:
                    nm_tp += 1
                elif label != NO_MATCH and res.prediction == NO_MATCH:
                    nm_fp += 1
                elif label == NO_MATCH:
                    nm_fn += 1
                if label != NO_MATCH:
                    recall5_n += 1
                    recall5_hit += label in [c.sku for c in res.candidates[:5]]
            if route(res, threshold) == "auto_accept":
                auto += 1
                auto_correct += ok
    gold_nm = sum(1 for r in runs for g in r.gold if g["sku"] == NO_MATCH)
    safe = lambda a, b: a / b if b else 0.0  # noqa: E731
    return {
        "docs": len(runs), "gold_items": n_gold, "pred_items": n_pred, "paired": n_pair,
        "extract_precision": safe(n_pair, n_pred), "extract_recall": safe(n_pair, n_gold),
        "top1_given_extraction": safe(correct_pairs, n_pair),
        "top1_end_to_end": safe(correct_pairs, n_gold),
        "candidate_recall_at5": safe(recall5_hit, recall5_n),
        "no_match_gold": gold_nm,
        "no_match_precision": safe(nm_tp, nm_tp + nm_fp), "no_match_recall": safe(nm_tp, nm_tp + nm_fn),
        "auto_rate": safe(auto, n_pred), "auto_precision": safe(auto_correct, auto),
        "auto_count": auto, "auto_errors": auto - auto_correct, "review_count": n_pred - auto,
    }


def choose_no_match_bar(pipe: Pipeline, dev: list[dict]) -> float:
    best = max(NO_MATCH_GRID, key=lambda t: (metrics(pipe.run(dev, t), 1.0)["top1_given_extraction"], -t))
    return best


def choose_threshold(dev_runs: list[DocRun]) -> float:
    """Lowest threshold on the grid whose dev auto-accept precision meets the target."""
    for t in THRESHOLD_GRID:
        m = metrics(dev_runs, t)
        if m["auto_count"] and m["auto_precision"] >= TARGET_PRECISION:
            return t
    return THRESHOLD_GRID[-1]


def learn_aliases(runs: list[DocRun], threshold: float, store: AliasStore) -> int:
    """Simulated human review: every item routed to review is corrected with its gold label.
    A part number the catalog did not recognize becomes a customer-scoped alias."""
    added = 0
    for r in runs:
        gold_of = {i: r.gold[j] for i, j in r.pairs}
        for i, res in enumerate(r.results):
            g = gold_of.get(i)
            if g is None or route(res, threshold) == "auto_accept" or g["sku"] == NO_MATCH:
                continue
            for tok in res.item.pn_tokens:
                exact = any("exact_pn" in c.via and c.sku == g["sku"] for c in res.candidates)
                if not exact:
                    added += store.add(r.customer, tok, g["sku"])
    return added


def alias_items(runs: list[DocRun], store: AliasStore) -> list[tuple[DocRun, int]]:
    out = []
    for r in runs:
        for i, res in enumerate(r.results):
            if any(store.get(r.customer, t) for t in res.item.pn_tokens):
                out.append((r, i))
    return out


# ------------------------------------------------------------------------------ report

def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def run_eval(data_dir: Path, out_dir: Path, llm_reranker=None, llm_extractor=None) -> str:
    gold = load_gold(data_dir)
    dev, test = split_docs(gold)
    pipe = Pipeline(data_dir)

    nm_bar = choose_no_match_bar(pipe, dev)
    dev_runs = pipe.run(dev, nm_bar, llm_extractor)
    thr = choose_threshold(dev_runs)
    test_runs = pipe.run(test, nm_bar, llm_extractor)
    if llm_reranker is not None:  # second opinion only on items below the dev-chosen threshold
        llm_reranker.threshold = thr
        for r in test_runs:
            r.results = [llm_reranker.review(res, pipe.matcher.by_sku) for res in r.results]
    mt = metrics(test_runs, thr)
    md = metrics(dev_runs, thr)

    lines = ["# RFQ extraction and matching: eval report", "",
             "Data: SYNTHETIC (generated by `rfqmatch.generate`, seed fixed). Real-world numbers will differ.", "",
             f"Split: {len(dev)} dev documents / {len(test)} test documents (by document, seed {SPLIT_SEED}).",
             f"Chosen on dev: no-match bar = {nm_bar:.2f}, auto-accept threshold = {thr:.2f} "
             f"(lowest grid value with dev auto-accept precision >= {pct(TARGET_PRECISION)}).",
             f"Extraction: {'LLM' if llm_extractor else 'deterministic parser'}. "
             f"Rerank: {'deterministic + LLM second opinion (headline and tradeoff tables only)' if llm_reranker else 'deterministic scorer'}.", "",
             "## Headline (test split)", "",
             "| Metric | Dev | Test |", "|---|---|---|"]
    rows = [
        ("Gold line items", "gold_items", False), ("Extracted line items", "pred_items", False),
        ("Extraction precision", "extract_precision", True), ("Extraction recall", "extract_recall", True),
        ("Candidate recall@5 (gold SKU in top 5)", "candidate_recall_at5", True),
        ("Top-1 accuracy, given correct extraction", "top1_given_extraction", True),
        ("Top-1 accuracy, end to end (over gold items)", "top1_end_to_end", True),
        ("NO_MATCH gold items", "no_match_gold", False),
        ("NO_MATCH precision", "no_match_precision", True), ("NO_MATCH recall", "no_match_recall", True),
        (f"Auto-accepted at threshold {thr:.2f}", "auto_rate", True),
        ("Precision of auto-accepted items", "auto_precision", True),
        ("Wrong auto-accepts (count)", "auto_errors", False),
    ]
    for name, key, is_pct in rows:
        fmt = pct if is_pct else str
        lines.append(f"| {name} | {fmt(md[key])} | {fmt(mt[key])} |")

    lines += ["", "## Accuracy vs automation (test split)", "",
              "Each row routes every extracted item: auto-accept if a SKU was predicted with confidence >= threshold,",
              "otherwise send to the human review queue (NO_MATCH predictions always go to review).", "",
              "| Threshold | Auto-accepted | Precision of auto-accepted | Wrong auto-accepts | Sent to review |",
              "|---|---|---|---|---|"]
    for t in THRESHOLD_GRID:
        m = metrics(test_runs, t)
        mark = " (chosen on dev)" if t == thr else ""
        lines.append(f"| {t:.2f}{mark} | {pct(m['auto_rate'])} | {pct(m['auto_precision'])} | "
                     f"{m['auto_errors']} | {pct(1 - m['auto_rate'])} |")

    # ablation
    lines += ["", "## Ablation (test split, top-1 accuracy given correct extraction)", "",
              "Each configuration has its own no-match bar chosen on dev.", "",
              "| Configuration | Top-1 | Candidate recall@5 | Auto-accepted at chosen threshold | Precision of auto-accepted |",
              "|---|---|---|---|---|"]
    configs = [
        ("Exact part number only", Flags(exact_pn=True, fuzzy_pn=False, text=False, attrs=False, aliases=False)),
        ("+ fuzzy part number", Flags(exact_pn=True, fuzzy_pn=True, text=False, attrs=False, aliases=False)),
        ("+ BM25 on descriptions", Flags(exact_pn=True, fuzzy_pn=True, text=True, attrs=False, aliases=False)),
        ("+ attribute parsing, filters, validation (full)", Flags(aliases=False)),
    ]
    for name, flags in configs:
        p2 = Pipeline(data_dir, flags=flags)
        bar = choose_no_match_bar(p2, dev)
        m = metrics(p2.run(test, bar), thr)
        lines.append(f"| {name} | {pct(m['top1_given_extraction'])} | {pct(m['candidate_recall_at5'])} | "
                     f"{pct(m['auto_rate'])} | {pct(m['auto_precision'])} |")

    # alias learning
    store = AliasStore()
    n_new = learn_aliases(dev_runs, thr, store)
    pipe_a = Pipeline(data_dir, aliases=store)
    dev_a = pipe_a.run(dev, nm_bar, llm_extractor)
    test_a = pipe_a.run(test, nm_bar, llm_extractor)
    mda, mta = metrics(dev_a, thr), metrics(test_a, thr)
    ai_test = alias_items(test_a, store)
    before_auto = sum(route(test_runs[[r.doc_id for r in test_runs].index(r.doc_id)].results[i], thr) == "auto_accept"
                      for r, i in ai_test)
    after_auto = sum(route(r.results[i], thr) == "auto_accept" for r, i in ai_test)
    lines += ["", "## Alias learning from human corrections", "",
              "Simulation: every dev item routed to review is corrected by a 'human' (the gold label). When the",
              "customer used a part number the catalog does not know (usually their own internal code), the",
              "correction is stored as a customer-scoped alias. The pipeline is then re-run.", "",
              f"Aliases learned from dev review queue: {n_new}", "",
              "| Split | Auto-accepted before | Auto-accepted after | Precision before | Precision after | Top-1 before | Top-1 after |",
              "|---|---|---|---|---|---|---|",
              f"| Dev (re-run on the corrected docs) | {pct(md['auto_rate'])} | {pct(mda['auto_rate'])} | "
              f"{pct(md['auto_precision'])} | {pct(mda['auto_precision'])} | {pct(md['top1_given_extraction'])} | "
              f"{pct(mda['top1_given_extraction'])} |",
              f"| Test (new docs, same customers) | {pct(mt['auto_rate'])} | {pct(mta['auto_rate'])} | "
              f"{pct(mt['auto_precision'])} | {pct(mta['auto_precision'])} | {pct(mt['top1_given_extraction'])} | "
              f"{pct(mta['top1_given_extraction'])} |", "",
              f"Test line items carrying a learned alias: {len(ai_test)}; auto-accepted before: {before_auto}, "
              f"after: {after_auto}."]

    # by reference mode
    lines += ["", "## Test top-1 accuracy by how the customer referenced the item", "",
              "| Reference style | Items | Top-1 (given extraction) | Auto-accepted |", "|---|---|---|---|"]
    by_mode: dict[str, list[int]] = {}
    for r in test_runs:
        for i, j in r.pairs:
            mode = r.gold[j]["ref_mode"]
            res = r.results[i]
            s = by_mode.setdefault(mode, [0, 0, 0])
            s[0] += 1
            s[1] += res.prediction == r.gold[j]["sku"]
            s[2] += route(res, thr) == "auto_accept"
    labels = {"mfr_pn": "Manufacturer part number (noisy)", "cust_pn": "Customer's own part number",
              "desc_only": "Description only", "no_match": "Not in catalog (gold NO_MATCH)"}
    for mode in ("mfr_pn", "desc_only", "cust_pn", "no_match"):
        if mode in by_mode:
            n, c, a = by_mode[mode]
            lines.append(f"| {labels[mode]} | {n} | {pct(c / n)} | {pct(a / n)} |")

    report = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = {p.sku: p for p in pipe.catalog}
    queue = [review_row(r.doc_id, res, catalog) for r in test_runs for res in r.results
             if route(res, thr) == "review"]
    (out_dir / "review_queue_test.json").write_text(json.dumps(queue, indent=2) + "\n")
    _write_csv(out_dir / "review_queue_test.csv", queue)
    (out_dir / "aliases_learned.json").write_text(json.dumps(store.to_rows(), indent=2) + "\n")
    return report


def _write_csv(path: Path, queue: list[dict]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "customer", "line", "qty", "uom", "source_snippet", "suggested", "confidence",
                    "reason", "cand1", "cand2", "cand3"])
        for q in queue:
            c = [f"{x['sku']} {x['mfr_pn']} ({x['score']:.2f})" for x in q["candidates"]] + ["", "", ""]
            w.writerow([q["doc_id"], q["customer"], q["line"], q["qty"], q["uom"], q["source_snippet"],
                        q["suggested"], q["confidence"], q["reason"], *c[:3]])
