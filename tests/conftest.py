import pytest

from rfqmatch.catalog import Product


def _p(sku, pre, mfr, pn, desc, **attrs):
    return Product(sku=sku, manufacturer=mfr, mfr_prefix=pre, mfr_pn=pn, category="x", description=desc,
                   attrs={k: str(v) for k, v in attrs.items()})


@pytest.fixture
def small_catalog():
    return [
        _p("SKU-1", "ACM", "Acme Fastening", "HB-0616-24-S6", "HEX BOLT 3/8-16 X 1-1/2 SS316",
           type="hex_bolt", size="0.375", thread="16", length="1.5", material="ss316"),
        _p("SKU-2", "ACM", "Acme Fastening", "HB-0616-24-S4", "HEX BOLT 3/8-16 X 1-1/2 SS304",
           type="hex_bolt", size="0.375", thread="16", length="1.5", material="ss304"),
        _p("SKU-3", "NRL", "Norland Industrial", "HXB.375-16X2.00-316", "HEX BOLT 3/8-16 X 2 SS316",
           type="hex_bolt", size="0.375", thread="16", length="2", material="ss316"),
        _p("SKU-4", "DFS", "Delta Fluid Systems", "DFS-EL90-08-BR", "90 DEG ELBOW 1/2 NPT BRASS",
           type="elbow_90", size="0.5", material="brass", end="npt"),
        _p("SKU-5", "PV", "Pyramid Valve Co", "PV-BV-100-S6-NPT", "BALL VALVE 1 NPT SS316",
           type="ball_valve", size="1", material="ss316", end="npt"),
        _p("SKU-6", "PV", "Pyramid Valve Co", "PV-BV-100-BR-NPT", "BALL VALVE 1 NPT BRASS",
           type="ball_valve", size="1", material="brass", end="npt"),
    ]
