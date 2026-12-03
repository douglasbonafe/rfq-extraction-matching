"""Catalog model and loading.

The catalog stands in for the ERP item master: one row per sellable SKU with
manufacturer, manufacturer part number, a description and structured attributes.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

ATTR_KEYS = ("type", "size", "thread", "length", "material", "end")


@dataclass(frozen=True)
class Product:
    sku: str
    manufacturer: str
    mfr_prefix: str
    mfr_pn: str
    category: str
    description: str
    attrs: dict = field(default_factory=dict, hash=False, compare=False)


def save_catalog(products: list[Product], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sku", "manufacturer", "mfr_prefix", "mfr_pn", "category", "description", "attrs_json"])
        for p in products:
            w.writerow([p.sku, p.manufacturer, p.mfr_prefix, p.mfr_pn, p.category, p.description,
                        json.dumps(p.attrs, sort_keys=True)])


def load_catalog(path: Path) -> list[Product]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            Product(
                sku=r["sku"], manufacturer=r["manufacturer"], mfr_prefix=r["mfr_prefix"],
                mfr_pn=r["mfr_pn"], category=r["category"], description=r["description"],
                attrs=json.loads(r["attrs_json"]),
            )
            for r in csv.DictReader(fh)
        ]
