"""Steps 2-6: normalization, candidate generation, reranking, confidence, routing, aliases.

Matching a customer's line to a catalog SKU is treated as retrieval + validation:
  - candidates come from several cheap retrievers (exact PN, fuzzy PN, BM25 on
    descriptions, structured attribute filter, learned aliases);
  - a deterministic scorer checks each candidate against the attributes parsed
    from the customer text and penalizes contradictions;
  - confidence combines the best score with its margin over the runner-up, so
    an ambiguous line (two SKUs fit equally) is routed to a human.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from .catalog import ATTR_KEYS, Product
from .extract import LineItem
from .normalize import extract_attrs, normalize_pn, normalize_text, pn_keys

NO_MATCH = "NO_MATCH"
HARD_KEYS = ("type", "size")


@dataclass
class Flags:
    """Which retrievers / checks are on. Used for the ablation table."""
    exact_pn: bool = True
    fuzzy_pn: bool = True
    text: bool = True
    attrs: bool = True
    aliases: bool = True


@dataclass
class Candidate:
    sku: str
    score: float
    pn_evidence: float = 0.0
    attr_evidence: float = 0.0
    text_sim: float = 0.0
    via: set[str] = field(default_factory=set)
    matched: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


@dataclass
class MatchResult:
    item: LineItem
    customer: str | None
    prediction: str
    confidence: float
    candidates: list[Candidate]
    reason: str
    query_attrs: dict
    llm_note: str = ""


class AliasStore:
    """Customer-scoped part-number aliases learned from human corrections."""

    def __init__(self) -> None:
        self._map: dict[tuple[str, str], str] = {}

    def add(self, customer: str | None, pn: str, sku: str) -> bool:
        key = (customer or "*", normalize_pn(pn))
        if not key[1] or self._map.get(key) == sku:
            return False
        self._map[key] = sku
        return True

    def get(self, customer: str | None, pn: str) -> str | None:
        n = normalize_pn(pn)
        return self._map.get((customer or "*", n)) or self._map.get(("*", n))

    def __len__(self) -> int:
        return len(self._map)

    def to_rows(self) -> list[dict]:
        return [{"customer": c, "pn": p, "sku": s} for (c, p), s in sorted(self._map.items())]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in docs) / max(1, len(docs))
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]
        self.inv: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t in set(d):
                self.inv[t].append(i)

    def top(self, query: list[str], k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.inv[t]:
                f = self.tf[i][t]
                dl = len(self.docs[i])
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


class Matcher:
    def __init__(self, catalog: list[Product], flags: Flags | None = None, aliases: AliasStore | None = None):
        self.catalog = catalog
        self.by_sku = {p.sku: p for p in catalog}
        self.flags = flags or Flags()
        self.aliases = aliases or AliasStore()
        self.pn_index: dict[str, list[str]] = defaultdict(list)
        for p in catalog:
            for k in pn_keys(p.mfr_pn):
                self.pn_index[k].append(p.sku)
        self.pn_keys_list = list(self.pn_index)
        self.norm_desc = {p.sku: normalize_text(f"{p.description} {p.manufacturer}") for p in catalog}
        self.skus = [p.sku for p in catalog]
        self.bm25 = BM25([self.norm_desc[s].split() for s in self.skus])
        self.by_type_size: dict[tuple[str, str], list[str]] = defaultdict(list)
        for p in catalog:
            self.by_type_size[(p.attrs.get("type", ""), p.attrs.get("size", ""))].append(p.sku)
        self.mfr_words = {p.mfr_prefix: p.manufacturer.split()[0].lower() for p in catalog}

    # ---------------------------------------------------------------- candidates
    def _retrieve(self, item: LineItem, customer: str | None, qnorm: str, qattrs: dict) -> dict[str, Candidate]:
        f = self.flags
        cands: dict[str, Candidate] = {}

        def add(sku: str, via: str, pn_ev: float = 0.0) -> None:
            c = cands.setdefault(sku, Candidate(sku, 0.0))
            c.via.add(via)
            c.pn_evidence = max(c.pn_evidence, pn_ev)

        for tok in item.pn_tokens:
            if f.aliases:
                hit = self.aliases.get(customer, tok)
                if hit and hit != NO_MATCH:
                    add(hit, "alias", 1.0)
            keys = pn_keys(tok)
            if f.exact_pn:
                for k in keys:
                    for sku in self.pn_index.get(k, []):
                        add(sku, "exact_pn", 1.0)
            if f.fuzzy_pn:
                for k in keys:
                    if len(k) < 6:
                        continue
                    for key, ratio, _ in process.extract(k, self.pn_keys_list, scorer=fuzz.ratio, limit=4,
                                                         score_cutoff=78):
                        ev = 0.8 * ratio / 100
                        for sku in self.pn_index[key]:
                            add(sku, "fuzzy_pn", ev)
        if f.text and qnorm:
            for idx, _ in self.bm25.top(qnorm.split(), 15):
                add(self.skus[idx], "bm25")
        if f.attrs and "type" in qattrs and "size" in qattrs:
            for sku in self.by_type_size.get((qattrs["type"], qattrs["size"]), []):
                add(sku, "attr_filter")
        return cands

    # ---------------------------------------------------------------- scoring
    def _score(self, c: Candidate, qnorm: str, qattrs: dict, mfr_hint: set[str]) -> None:
        p = self.by_sku[c.sku]
        f = self.flags
        c.text_sim = fuzz.token_sort_ratio(qnorm, self.norm_desc[c.sku]) / 100 if qnorm else 0.0
        if f.attrs:
            for k in ATTR_KEYS:
                if k in qattrs and k in p.attrs:
                    (c.matched if qattrs[k] == p.attrs[k] else c.conflicts).append(k)
            n_cand = len(p.attrs)
            c.attr_evidence = max(0.0, (len(c.matched) - 1.5 * len(c.conflicts)) / n_cand) * 0.95
            pn_ev = c.pn_evidence - 0.3 * len(c.conflicts)
            score = max(pn_ev, c.attr_evidence) + 0.1 * min(max(pn_ev, 0), c.attr_evidence)
            score += 0.05 * c.text_sim
        else:
            score = max(c.pn_evidence, 0.85 * c.text_sim if f.text else 0.0)
        if mfr_hint:
            score += 0.03 if p.mfr_prefix in mfr_hint else -0.15
        c.score = round(min(score, 1.0), 4)

    def find_pn_spans(self, raw: str) -> tuple[list[str], str]:
        """Find part numbers written with spaces or odd separators ('HB 0420 40 G8') by testing runs of
        consecutive tokens against the catalog PN index. Returns (pn strings, text with them removed)."""
        toks = raw.split()
        used = [False] * len(toks)
        found: list[str] = []
        clean = [t.strip(",;:()[]") for t in toks]

        def joined(i: int, n: int) -> str:
            j = normalize_pn("".join(clean[i:i + n]))
            return "" if len(j) < 6 or j.isdigit() or j.isalpha() else j

        # pass 1: exact hits, longest runs first
        for n in range(min(6, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                j = joined(i, n)
                if j and not any(used[i:i + n]) and any(k in self.pn_index for k in pn_keys(j)):
                    found.append(" ".join(clean[i:i + n]))
                    used[i:i + n] = [True] * n
        # pass 2: fuzzy hits on multi-token runs; per start position keep the best run (shortest on ties)
        if self.flags.fuzzy_pn:
            i = 0
            while i < len(toks):
                best = (0.0, 0)
                for n in range(2, min(6, len(toks) - i) + 1):
                    j = joined(i, n)
                    if not j or len(j) < 8 or any(used[i:i + n]):
                        continue
                    hit = process.extractOne(j, self.pn_keys_list, scorer=fuzz.ratio, score_cutoff=88)
                    if hit and hit[1] > best[0]:
                        best = (hit[1], n)
                if best[1]:
                    n = best[1]
                    found.append(" ".join(clean[i:i + n]))
                    used[i:i + n] = [True] * n
                    i += n
                else:
                    i += 1
        rest = " ".join(t for t, u in zip(toks, used) if not u)
        return found, rest

    def match(self, item: LineItem, customer: str | None, no_match_below: float = 0.55) -> MatchResult:
        spans, desc_text = self.find_pn_spans(item.raw_text) if (self.flags.exact_pn or self.flags.fuzzy_pn) \
            else ([], item.raw_text)
        if spans:
            item.pn_tokens = list(dict.fromkeys(item.pn_tokens + spans))
        qnorm = normalize_text(desc_text)
        qattrs = extract_attrs(desc_text, qnorm)
        mfr_hint = {pre for pre, w in self.mfr_words.items() if f" {w} " in f" {qnorm} "}
        mfr_hint |= {pre for tok in item.pn_tokens for pre in self.mfr_words
                     if normalize_pn(tok).startswith(pre) and pre != "PV"}
        cands = self._retrieve(item, customer, qnorm, qattrs)
        for c in cands.values():
            self._score(c, qnorm, qattrs, mfr_hint)
        ranked = sorted(cands.values(), key=lambda c: (-c.score, c.sku))
        if self.flags.attrs:  # hard filter: a candidate contradicting type or size is not a match
            ranked = [c for c in ranked
                      if not (set(c.conflicts) & set(HARD_KEYS)) or c.via & {"alias", "exact_pn"}]
        top = ranked[0] if ranked else None
        second = ranked[1].score if len(ranked) > 1 else 0.0
        if top is None or top.score < no_match_below:
            best = top.score if top else 0.0
            return MatchResult(item, customer, NO_MATCH, round(1 - best, 4), ranked[:5],
                               "no candidate passed validation" if top is None else
                               f"best candidate score {best:.2f} below no-match bar", qattrs)
        margin = top.score - second
        confidence = top.score * min(1.0, 0.55 + margin / 0.25 * 0.45)
        why = [f"via {'+'.join(sorted(top.via))}"]
        if top.matched:
            why.append(f"attrs agree: {','.join(top.matched)}")
        if top.conflicts:
            why.append(f"attrs conflict: {','.join(top.conflicts)}")
        why.append(f"margin {margin:.2f}")
        return MatchResult(item, customer, top.sku, round(confidence, 4), ranked[:5], "; ".join(why), qattrs)


def route(result: MatchResult, threshold: float) -> str:
    """auto_accept only for a SKU prediction at or above the threshold; everything else goes to a person."""
    if result.prediction != NO_MATCH and result.confidence >= threshold:
        return "auto_accept"
    return "review"


def review_row(doc_id: str, r: MatchResult, catalog: dict[str, Product]) -> dict:
    return {
        "doc_id": doc_id,
        "customer": r.customer,
        "line": r.item.line_no,
        "qty": r.item.qty,
        "uom": r.item.uom,
        "source_snippet": r.item.source,
        "extracted_text": r.item.raw_text,
        "suggested": r.prediction,
        "confidence": r.confidence,
        "reason": r.reason,
        "llm_note": r.llm_note,
        "candidates": [
            {"sku": c.sku, "mfr_pn": catalog[c.sku].mfr_pn, "description": catalog[c.sku].description,
             "score": c.score, "via": sorted(c.via)}
            for c in r.candidates[:3]
        ],
    }
