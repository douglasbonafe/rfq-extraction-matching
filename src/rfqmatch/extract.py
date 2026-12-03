"""Step 1: read a document and extract line items (deterministic offline path).

Handles three shapes: column tables (PDF text layer or tab/pipe tables in email),
bulleted lists, and prose sentences. A line item needs a quantity (with a unit or
a 'qty' label); everything else is treated as noise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import is_pn_like


@dataclass
class LineItem:
    line_no: int
    qty: int
    uom: str
    raw_text: str
    pn_tokens: list[str] = field(default_factory=list)
    source: str = ""  # the original line/segment, for the review queue


UOM_MAP = {"pcs": "EA", "pc": "EA", "pieces": "EA", "piece": "EA", "ea": "EA", "each": "EA", "units": "EA",
           "unit": "EA", "pairs": "PR", "pair": "PR", "pr": "PR", "rolls": "RL", "roll": "RL", "rl": "RL"}
_UOM_ALT = "|".join(sorted(UOM_MAP, key=len, reverse=True))
QTY_LABEL_RE = re.compile(r"\b(?:qty|quantity)\s*[:#]?\s*(\d{1,5})\b\.?", re.I)
QTY_UOM_RE = re.compile(rf"\(?\b(\d{{1,5}})\s*({_UOM_ALT})\b\.?\)?(?:\s*of(?:\s+the)?\b)?:?", re.I)
HEADER_PREFIXES = ("from:", "to:", "subject:", "cc:", "date:", "rfq no", "buyer:", "phone")
LEAD_INS = re.compile(r"^(?:we need|we also need|please also quote|please quote|add|also looking for|"
                      r"could you also quote|need)\b[\s:]*", re.I)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(p.extract_text(extraction_mode="layout") for p in reader.pages)
    return path.read_text(encoding="utf-8")


def detect_customer(text: str, customers: list[dict]) -> str | None:
    low = text.lower()
    for c in customers:
        if c["domain"] in low:
            return c["code"]
    for c in customers:
        if c["name"].lower() in low:
            return c["code"]
    return None


def _is_header(line: str) -> bool:
    low = line.lower()
    return "qty" in low and ("description" in low or "part" in low)


def _split_cols(header: str) -> tuple[str, list[tuple[str, int]]]:
    if "\t" in header:
        return "\t", [(h.strip().lower(), i) for i, h in enumerate(header.split("\t"))]
    if "|" in header:
        return "|", [(h.strip().lower(), i) for i, h in enumerate(header.split("|"))]
    cols = [(m.group(0).lower(), m.start()) for m in re.finditer(r"\S+(?: \S+)*", header)]
    return "pos", cols


def _col_index(cols: list[tuple[str, int]], *names: str) -> int | None:
    for i, (h, _) in enumerate(cols):
        if any(n in h for n in names):
            return i
    return None


def _parse_table(lines: list[str], start: int) -> tuple[list[LineItem], int]:
    header = lines[start]
    mode, cols = _split_cols(header)
    iq, iu = _col_index(cols, "qty"), _col_index(cols, "uom", "unit")
    ip, idsc = _col_index(cols, "part", "item"), _col_index(cols, "desc")
    items: list[LineItem] = []
    i = start + 1
    while i < len(lines) and lines[i].strip():
        row = lines[i]
        if mode == "pos":
            starts = [p for _, p in cols] + [10**6]
            cells = [row[starts[k]:starts[k + 1]].strip() for k in range(len(cols))]
        else:
            cells = [c.strip() for c in row.split(mode)]
            cells += [""] * (len(cols) - len(cells))
        qty_cell = cells[iq] if iq is not None else ""
        if qty_cell.isdigit():
            pn = cells[ip] if ip is not None else ""
            desc = cells[idsc] if idsc is not None else ""
            uom = UOM_MAP.get((cells[iu] if iu is not None else "ea").lower(), "EA")
            items.append(LineItem(i + 1, int(qty_cell), uom, f"{pn} {desc}".strip(),
                                  [pn] if pn else [t for t in desc.split() if is_pn_like(t)], row.strip()))
        i += 1
    return items, i


def _clean_item_text(seg: str, qty_span: tuple[int, int]) -> str:
    t = (seg[:qty_span[0]] + " " + seg[qty_span[1]:]).strip()
    t = re.sub(r"^(?:[-*•]|\d{1,2}[.)])\s+", "", t)
    t = LEAD_INS.sub("", t).strip()
    t = re.sub(r"^(?:of(?: the)?|the)\s+", "", t, flags=re.I)
    t = t.strip(" -,:;")
    t = re.sub(r"\s+-\s*$", "", t)
    t = t.rstrip(".")
    return " ".join(t.split()).strip(" -,")


def parse_line_items(text: str) -> list[LineItem]:
    lines = text.splitlines()
    items: list[LineItem] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_header(line):
            got, i = _parse_table(lines, i)
            items += got
            continue
        if not line.strip() or line.strip().lower().startswith(HEADER_PREFIXES):
            i += 1
            continue
        for seg in SENTENCE_SPLIT.split(line.strip()):
            m = QTY_LABEL_RE.search(seg)
            uom = "EA"
            if not m:
                m = QTY_UOM_RE.search(seg)
                if not m:
                    continue
                uom = UOM_MAP[m.group(2).lower()]
            raw = _clean_item_text(seg, m.span())
            if not raw:
                continue
            items.append(LineItem(i + 1, int(m.group(1)), uom, raw,
                                  [t.strip(",.;:()") for t in raw.split() if is_pn_like(t)], seg))
        i += 1
    return items
