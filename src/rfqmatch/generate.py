"""Seeded, deterministic generator for the SYNTHETIC benchmark.

Produces:
  data/catalog.csv        ~500 SKUs (fasteners, pipe fittings, valves)
  data/customers.json     customer master (name, email domain)
  data/rfqs/*.txt|*.pdf   ~150 RFQ documents (email bodies and PDFs)
  data/gold.jsonl         gold line items per document, with the correct SKU or NO_MATCH

Every company, person, part number and address here is invented.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .catalog import Product, save_catalog

SEED = 20261203

# --------------------------------------------------------------------------------------
# Canonical vocab
# --------------------------------------------------------------------------------------

FRACTIONS = {
    0.25: "1/4", 0.3125: "5/16", 0.375: "3/8", 0.5: "1/2", 0.625: "5/8", 0.75: "3/4",
    0.875: "7/8", 1.0: "1", 1.25: "1-1/4", 1.5: "1-1/2", 2.0: "2", 2.5: "2-1/2", 3.0: "3",
}
UNC = {0.25: 20, 0.3125: 18, 0.375: 16, 0.5: 13, 0.625: 11, 0.75: 10, 0.875: 9}
UNF = {0.25: 28, 0.375: 24, 0.5: 20}

FASTENER_TYPES = {  # type: (ACM code, NRL code, catalog name)
    "hex_bolt": ("HB", "HXB", "HEX BOLT"),
    "socket_cap_screw": ("SC", "SHC", "SOCKET HD CAP SCREW"),
    "hex_nut": ("HN", "HXN", "HEX NUT"),
    "flat_washer": ("FW", "FLW", "FLAT WASHER"),
}
FASTENER_MATS = {  # material: (ACM code, NRL code, catalog text)
    "ss316": ("S6", "316", "SS316"),
    "ss304": ("S4", "304", "SS304"),
    "zinc_steel": ("ZP", "ZN", "STEEL ZINC PLATED"),
    "gr8_steel": ("G8", "G8", "GRADE 8 STEEL"),
}
FITTING_TYPES = {  # type: (DFS code, KST code, catalog name)
    "elbow_90": ("EL90", "E9", "90 DEG ELBOW"),
    "elbow_45": ("EL45", "E4", "45 DEG ELBOW"),
    "tee": ("TEE", "TE", "TEE"),
    "coupling": ("CPL", "CP", "COUPLING"),
    "hex_nipple": ("NIP", "NP", "HEX NIPPLE"),
    "cap": ("CAP", "CA", "PIPE CAP"),
}
VALVE_TYPES = {  # type: (code, catalog name)
    "ball_valve": ("BV", "BALL VALVE"),
    "gate_valve": ("GV", "GATE VALVE"),
    "check_valve": ("CV", "SWING CHECK VALVE"),
}
PIPE_MATS = {  # material: (code, KST letter, catalog text)
    "brass": ("BR", "B", "BRASS"),
    "ss316": ("S6", "S", "SS316"),
    "carbon_steel": ("CS", "C", "CARBON STEEL"),
}
PIPE_SIZES = [0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
ENDS = {"npt": "NPT", "sw": "SOCKET WELD"}

MANUFACTURERS = {
    "ACM": "Acme Fastening",
    "NRL": "Norland Industrial",
    "DFS": "Delta Fluid Systems",
    "KST": "Kestrel Supply",
    "PV": "Pyramid Valve Co",
}

CUSTOMERS = [
    ("HOL", "Hollister Fabrication", "hollisterfab.com", True),
    ("BRW", "Brightwater Process Systems", "brightwaterps.com", True),
    ("MRC", "Marston Rail Components", "marstonrail.com", False),
    ("GLD", "Goldline Mechanical", "goldlinemech.com", True),
    ("TRV", "Trevino Pump & Valve", "trevinopv.com", True),
    ("ALP", "Alpine Food Equipment", "alpinefoodeq.com", False),
    ("NWS", "Northway Shipyards", "northwayship.com", True),
    ("CED", "Cedar Ridge Power", "cedarridgepwr.com", False),
    ("KIN", "Kingsley HVAC Contractors", "kingsleyhvac.com", True),
    ("PRT", "Portside Chemical", "portsidechem.com", False),
]
FIRST = ["Dana", "Luis", "Priya", "Mark", "Elena", "Tom", "Aisha", "Greg", "Mei", "Ravi", "Sara", "Owen"]
LAST = ["Keller", "Ortiz", "Nair", "Brooks", "Vasquez", "Chen", "Patel", "Fischer", "Lund", "Morris"]


def frac(x: float) -> str:
    return FRACTIONS.get(x, f"{x:g}")


# --------------------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------------------

def _fastener_products(rng: random.Random) -> list[dict]:
    diams = [(d, t, "UNC") for d, t in UNC.items() if d <= 0.75] + [(d, t, "UNF") for d, t in UNF.items()]
    lengths = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    combos: dict[str, list[dict]] = {k: [] for k in FASTENER_TYPES}
    for ftype in FASTENER_TYPES:
        for mat in FASTENER_MATS:
            if ftype == "flat_washer":
                for d in sorted({d for d, _, _ in diams}):
                    combos[ftype].append({"type": ftype, "size": d, "material": mat})
                continue
            for d, tpi, _ in diams:
                if ftype == "hex_nut":
                    combos[ftype].append({"type": ftype, "size": d, "thread": tpi, "material": mat})
                    continue
                for ln in lengths:
                    if ln < d * 2 and ln < 1.0:
                        continue
                    combos[ftype].append({"type": ftype, "size": d, "thread": tpi, "length": ln, "material": mat})
    targets = {"hex_bolt": 120, "socket_cap_screw": 70, "hex_nut": 30, "flat_washer": 20}
    out = []
    for ftype, n in targets.items():
        out += rng.sample(combos[ftype], min(n, len(combos[ftype])))
    return out


def _fitting_products(rng: random.Random) -> list[dict]:
    combos = [{"type": t, "size": s, "material": m, "end": "npt"}
              for t in FITTING_TYPES for s in PIPE_SIZES for m in PIPE_MATS]
    return rng.sample(combos, 140)


def _valve_products(rng: random.Random) -> list[dict]:
    combos = [{"type": t, "size": s, "material": m, "end": e}
              for t in VALVE_TYPES for s in PIPE_SIZES for m in PIPE_MATS for e in ENDS]
    return rng.sample(combos, 120)


def _catalog_entry(a: dict, rng: random.Random) -> tuple[str, str, str, str]:
    """Return (category, mfr_prefix, mfr_pn, description) for an attribute set."""
    t, s, m = a["type"], a["size"], a["material"]
    if t in FASTENER_TYPES:
        acm_t, nrl_t, name = FASTENER_TYPES[t]
        acm_m, nrl_m, mtxt = FASTENER_MATS[m]
        pre = rng.choice(["ACM", "NRL"])
        d16 = round(s * 16)
        if t == "flat_washer":
            pn = f"FW-{d16:02d}-{acm_m}" if pre == "ACM" else f"FLW.{round(s*1000):03d}-{nrl_m}"
            desc = f"{name} {frac(s)} {mtxt}"
        elif t == "hex_nut":
            pn = (f"HN-{d16:02d}{a['thread']}-{acm_m}" if pre == "ACM"
                  else f"HXN.{round(s*1000):03d}-{a['thread']}-{nrl_m}")
            desc = f"{name} {frac(s)}-{a['thread']} {mtxt}"
        else:
            ln = a["length"]
            pn = (f"{acm_t}-{d16:02d}{a['thread']}-{round(ln*16):02d}-{acm_m}" if pre == "ACM"
                  else f"{nrl_t}.{round(s*1000):03d}-{a['thread']}X{ln:.2f}-{nrl_m}")
            desc = f"{name} {frac(s)}-{a['thread']} X {frac(ln)} {mtxt}"
        return "fastener", pre, pn, desc
    if t in FITTING_TYPES:
        dfs_t, kst_t, name = FITTING_TYPES[t]
        code, letter, mtxt = PIPE_MATS[m]
        pre = rng.choice(["DFS", "KST"])
        pn = (f"DFS-{dfs_t}-{round(s*16):02d}-{code}" if pre == "DFS"
              else f"K{kst_t}-{round(s*100):03d}-{letter}")
        return "fitting", pre, pn, f"{name} {frac(s)} NPT {mtxt}"
    vcode, name = VALVE_TYPES[t]
    code, _, mtxt = PIPE_MATS[m]
    pre = rng.choice(["PV", "DFS"])
    end = a["end"].upper()
    pn = (f"PV-{vcode}-{round(s*100):03d}-{code}-{end}" if pre == "PV"
          else f"DFS-{vcode}{round(s*16):02d}-{code}-{end}")
    return "valve", pre, pn, f"{name} {frac(s)} {ENDS[a['end']]} {mtxt}"


def build_catalog(rng: random.Random) -> list[Product]:
    attrs = _fastener_products(rng) + _fitting_products(rng) + _valve_products(rng)
    rng.shuffle(attrs)
    products = []
    for i, a in enumerate(attrs):
        cat, pre, pn, desc = _catalog_entry(a, rng)
        clean = {k: (str(v) if not isinstance(v, float) else f"{v:g}") for k, v in a.items()}
        products.append(Product(sku=f"SKU-{10001 + i}", manufacturer=MANUFACTURERS[pre], mfr_prefix=pre,
                                mfr_pn=pn, category=cat, description=desc, attrs=clean))
    return products


# --------------------------------------------------------------------------------------
# Noisy customer-side rendering
# --------------------------------------------------------------------------------------

def _size_text(x: float, rng: random.Random, pipe: bool = False) -> str:
    f = frac(x)
    style = rng.random()
    if style < 0.45:
        s = f
    elif style < 0.65:
        s = f.replace("-", " ") if "-" in f else f
    elif style < 0.85:
        s = f"{x:g}" if x >= 1 else f"{x:g}".lstrip("0") if rng.random() < 0.5 else f"{x:g}"
    else:
        s = f"{x:.2f}"
    suffix = rng.choice(['"', '"', "in", " in", ""]) if pipe else rng.choice(['"', "", "", "in"])
    return s + suffix


MAT_WORDS = {
    "ss316": ["316 stainless", "SS316", "316SS", "S/S 316", "stainless 316", "316 SS"],
    "ss304": ["304 SS", "18-8 stainless", "SS304", "304 stainless", "S/S 304"],
    "zinc_steel": ["zinc plated", "ZP", "zinc plated steel", "zinc"],
    "gr8_steel": ["grade 8", "GR8", "Gr. 8", "grade 8 steel"],
    "brass": ["brass", "BRS", "brass", "Brass"],
    "carbon_steel": ["carbon steel", "CS", "black iron", "C/S"],
}
TYPE_WORDS = {
    "hex_bolt": ["hex bolt", "hex cap screw", "HHCS", "hex head bolt", "bolt hex"],
    "socket_cap_screw": ["socket head cap screw", "SHCS", "socket cap screw", "allen cap screw"],
    "hex_nut": ["hex nut", "finished hex nut", "nut hex"],
    "flat_washer": ["flat washer", "washer flat", "USS flat washer"],
    "elbow_90": ["90 elbow", "90 deg ell", "90 ELL", "elbow 90", "90 degree elbow"],
    "elbow_45": ["45 elbow", "45 deg ell", "45 ELL", "elbow 45"],
    "tee": ["tee", "equal tee", "TEE", "straight tee"],
    "coupling": ["coupling", "full coupling", "cplg", "CPLG"],
    "hex_nipple": ["hex nipple", "hex nip", "close hex nipple"],
    "cap": ["cap", "pipe cap", "end cap"],
    "ball_valve": ["ball valve", "BV", "full port ball valve", "2-pc ball valve"],
    "gate_valve": ["gate valve", "GV", "gate vlv"],
    "check_valve": ["check valve", "swing check", "CHK valve", "swing check valve"],
}
END_WORDS = {"npt": ["NPT", "threaded", "FNPT", "NPT"], "sw": ["socket weld", "SW", "S/W"]}


def _typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 5]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    if rng.random() < 0.5:
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    else:
        w = w[:j] + w[j + 1:]
    words[i] = w
    return " ".join(words)


def render_description(a: dict, rng: random.Random, vague: bool = False, full: bool = False) -> str:
    t = a["type"]
    s = float(a["size"])
    typ = rng.choice(TYPE_WORDS[t])
    mat = rng.choice(MAT_WORDS[a["material"]])
    if vague and rng.random() < 0.6:
        mat = ""  # customer-PN lines often drop the material
    elif not full and rng.random() < 0.08:
        mat = ""  # some buyers leave the material out even without a part number
    if t in FASTENER_TYPES:
        size = _size_text(s, rng)
        thread = a.get("thread")
        tpi = int(thread) if thread else None
        pitch = f"-{tpi}" if tpi else ""
        if tpi and rng.random() < 0.3:
            pitch = " UNC" if UNC.get(s) == tpi else " UNF"
            pitch_after = True
        else:
            pitch_after = False
        if t == "flat_washer":
            body = rng.choice([f"{size} {typ} {mat}", f"{typ} {size} {mat}"])
        elif t == "hex_nut":
            body = rng.choice([f"{size}{'' if pitch_after else pitch} {typ} {mat}{pitch if pitch_after else ''}",
                               f"{typ} {size}{'' if pitch_after else pitch} {mat}{pitch if pitch_after else ''}"])
        else:
            ln = _size_text(float(a["length"]), rng)
            dims = f"{size}{'' if pitch_after else pitch} x {ln}"
            if pitch_after:
                dims += pitch
            body = rng.choice([f"{dims} {typ} {mat}", f"{typ} {dims} {mat}", f"{typ}, {mat}, {dims}"])
            if rng.random() < 0.25:
                body = body.upper()
    else:
        size = _size_text(s, rng, pipe=True)
        end = rng.choice(END_WORDS[a.get("end", "npt")])
        if t in FITTING_TYPES and rng.random() < 0.4 and not full:
            end = ""
        body = rng.choice([f"{size} {mat} {typ} {end}", f"{typ} {size} {end} {mat}", f"{mat} {typ}, {size} {end}"])
    body = " ".join(body.replace(" ,", ",").split()).strip(" ,")
    if rng.random() < 0.15:
        body = _typo(body, rng)
    return body


def render_pn(p: Product, rng: random.Random) -> str:
    pn = p.mfr_pn
    r = rng.random()
    if r < 0.30:
        out = pn
    elif r < 0.45:
        out = "".join(ch for ch in pn if ch.isalnum())
    elif r < 0.55:
        out = pn.replace("-", " ").replace(".", " ")
    elif r < 0.65:
        out = pn.lower()
    elif r < 0.75 and pn.startswith(p.mfr_prefix + "-"):
        out = pn[len(p.mfr_prefix) + 1:]
    elif r < 0.85:
        out = f"{p.mfr_prefix} {pn}" if not pn.startswith(p.mfr_prefix) else pn.replace("-", "", 1)
    else:
        out = pn.replace("-", "/")
    if rng.random() < 0.12:  # OCR-ish / typing confusion
        swaps = {"0": "O", "O": "0", "5": "S", "S": "5", "1": "I", "8": "B"}
        cand = [i for i, ch in enumerate(out) if ch in swaps]
        if cand:
            i = rng.choice(cand)
            out = out[:i] + swaps[out[i]] + out[i + 1:]
    return out


# Off-catalog items (gold = NO_MATCH). Several are near-misses of real catalog items.
def render_no_match(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(8)
    if kind == 0:
        return f"7/8-9 x {rng.choice(['3', '4', '4-1/2'])} hex bolt {rng.choice(['grade 8', '316 SS'])}", "EA"
    if kind == 1:
        return f"{rng.choice(['2-1/2', '3', '4'])}\" {rng.choice(['brass', 'carbon steel'])} ball valve NPT", "EA"
    if kind == 2:
        return f"{rng.choice(['1/2', '3/4', '1'])}\" titanium 90 elbow NPT", "EA"
    if kind == 3:
        return f"PTFE thread seal tape {rng.choice(['1/2', '3/4'])}in x 520in", "RL"
    if kind == 4:
        return f"nitrile coated work gloves size {rng.choice(['M', 'L', 'XL'])}", "PR"
    if kind == 5:
        return f"ACM HB-14{rng.choice(['09', '10'])}-48-S6 hex bolt 7/8 x 3 SS316", "EA"
    if kind == 6:
        return f"{rng.choice(['1/2', '1'])}\" PVC sch 80 tee socket", "EA"
    return f"M{rng.choice(['10', '12'])} x 1.5 x {rng.choice(['40', '50'])}mm metric hex bolt class 8.8", "EA"


# --------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------

@dataclass
class GoldItem:
    line: int
    qty: int
    uom: str
    raw_text: str
    sku: str
    ref_mode: str


NOISE_LINES = [
    "Please include lead time and freight to our dock.",
    "Delivery required within 2 weeks of PO.",
    "Reference our PO 45512 from last quarter for pricing.",
    "Terms: Net 30. Ship to: 4100 Harbor Blvd, Suite 200.",
    "Phone: 555-0142 ext 31",
    "Quote valid for 30 days please.",
    "We run 3 shifts so partial shipments are fine.",
    "Certs (MTRs) required on all stainless items.",
    "Need by 12/18 if possible.",
    # traps: quantities that are not requests
    "Last month we bought 500 pcs from another vendor at a better price.",
    "Our previous order of 40 each arrived damaged, please pack better.",
]

QTY_STYLES_LIST = ["{q} pcs", "{q} EA", "{q} each", "qty {q}", "Qty: {q}", "({q} pcs)", "{q} pc"]
UOM_WORD = {"EA": ["pcs", "EA", "each", "pieces"], "PR": ["pairs", "pr"], "RL": ["rolls", "rl"]}


def _qty(rng: random.Random, uom: str) -> tuple[int, str]:
    q = rng.choice([2, 4, 5, 6, 10, 12, 20, 24, 25, 40, 50, 75, 100, 150, 200, 250, 500, 1000])
    if uom == "EA":
        return q, rng.choice(QTY_STYLES_LIST).format(q=q)
    return q, f"{q} {rng.choice(UOM_WORD[uom])}"


def near_miss(rng: random.Random, products: list[Product]) -> str:
    """An item that looks like it belongs in the catalog (every attribute value exists there) but whose
    combination is not stocked, e.g. a bolt length the catalog does not carry. Gold label: NO_MATCH."""
    stocked = {tuple(sorted(p.attrs.items())) for p in products}
    while True:
        base = dict(rng.choice(products).attrs)
        key = rng.choice([k for k in ("length", "material", "size", "end") if k in base])
        pool = sorted({p.attrs[key] for p in products if p.attrs.get("type") == base["type"] and key in p.attrs})
        base[key] = rng.choice(pool)
        if tuple(sorted(base.items())) not in stocked:
            break
    a = {k: (float(v) if k in ("size", "length") else v) for k, v in base.items()}
    return render_description(a, rng, full=True)


def _make_items(rng, products, cust, favorites, cust_pn_map, uses_cust_pn):
    """Return line items as dicts with the part number and description kept apart,
    so table layouts can put them in separate columns."""
    n = rng.randint(3, 9)
    items = []
    for _ in range(n):
        if rng.random() < 0.10:
            text, uom = (near_miss(rng, products), "EA") if rng.random() < 0.4 else render_no_match(rng)
            items.append({"sku": "NO_MATCH", "pn": "", "desc": text, "text": text, "uom": uom, "mode": "no_match"})
            continue
        fav = rng.random() < 0.6
        p = rng.choice(favorites) if fav else rng.choice(products)
        r = rng.random()
        if fav and uses_cust_pn and r < 0.35:
            code = cust_pn_map.setdefault(p.sku, f"{cust}-{rng.randint(10000, 99999)}")
            desc = render_description(p.attrs, rng, vague=True)
            text = rng.choice([f"{code} {desc}", f"{code} - {desc}", f"our P/N {code}, {desc}"])
            items.append({"sku": p.sku, "pn": code, "desc": desc, "text": text, "uom": "EA", "mode": "cust_pn"})
        elif r < 0.75:
            pn = render_pn(p, rng)
            desc = "" if rng.random() < 0.2 else render_description(p.attrs, rng)
            text = pn if not desc else rng.choice([f"{pn} {desc}", f"{desc} ({pn})", f"{pn} - {desc}"])
            items.append({"sku": p.sku, "pn": pn, "desc": desc, "text": text, "uom": "EA", "mode": "mfr_pn"})
        else:
            desc = render_description(p.attrs, rng)
            if rng.random() < 0.5:
                desc = f"{p.manufacturer.split()[0]} {desc}" if rng.random() < 0.5 else f"{desc}, {p.manufacturer}"
            items.append({"sku": p.sku, "pn": "", "desc": desc, "text": desc, "uom": "EA", "mode": "desc_only"})
    return items


def _email_header(rng, cust_name, domain, rfq_no):
    who = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    email = f"{who.split()[0].lower()}.{who.split()[1].lower()}@{domain}"
    return who, [f"From: {who} <{email}>", "To: quotes@example-distributor.com",
                 f"Subject: RFQ {rfq_no} - {cust_name}", ""]


def _render_email(rng, fmt, items, cust_name, domain, rfq_no):
    who, lines = _email_header(rng, cust_name, domain, rfq_no)
    lines.append(rng.choice(["Hi team,", "Hello,", "Good morning,", "Hi,"]))
    lines.append(rng.choice(["Please quote the following:", "Requesting pricing and availability on:",
                             "Can you quote the items below?"]))
    if rng.random() < 0.5:
        lines.append(rng.choice(NOISE_LINES))
    lines.append("")
    gold: list[GoldItem] = []
    if fmt == "email_table":
        sep = rng.choice(["\t", " | "])
        lines.append(sep.join(["Line", "Qty", "UOM", "Part #", "Description"]))
        for i, it in enumerate(items, 1):
            q, _ = _qty(rng, it["uom"])
            lines.append(sep.join([str(i), str(q), it["uom"], it["pn"], it["desc"]]))
            gold.append(GoldItem(i, q, it["uom"], f"{it['pn']} {it['desc']}".strip(), it["sku"], it["mode"]))
    elif fmt == "email_list":
        for i, it in enumerate(items, 1):
            sku, text, uom, mode = it["sku"], it["text"], it["uom"], it["mode"]
            q, qtxt = _qty(rng, uom)
            bullet = rng.choice(["- ", "* ", f"{i}. ", f"{i}) "])
            lines.append(rng.choice([f"{bullet}{qtxt}  {text}", f"{bullet}{text} - {qtxt}", f"{bullet}{text}, {qtxt}"]))
            gold.append(GoldItem(i, q, uom, text, sku, mode))
    else:  # prose
        para: list[str] = []
        for i, it in enumerate(items, 1):
            sku, text, uom, mode = it["sku"], it["text"], it["uom"], it["mode"]
            q, _ = _qty(rng, uom)
            u = rng.choice(UOM_WORD[uom])
            para.append(rng.choice([
                f"We need {q} {u} of {text}.",
                f"Please also quote {q} {u} {text}.",
                f"Add {q} {u} of the {text}.",
                f"Also looking for {q} {u}: {text}.",
            ]))
            gold.append(GoldItem(i, q, uom, text, sku, mode))
            if rng.random() < 0.2:
                para.append(rng.choice(NOISE_LINES))
        # two or three sentences per paragraph line
        k = 0
        while k < len(para):
            step = rng.choice([1, 2, 3])
            lines.append(" ".join(para[k:k + step]))
            k += step
    lines.append("")
    lines.append(rng.choice(NOISE_LINES))
    lines += ["", "Thanks,", who, cust_name]
    return "\n".join(lines) + "\n", gold


def _render_pdf(rng, items, cust_name, domain, rfq_no, path: Path) -> list[GoldItem]:
    from fpdf import FPDF

    who = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    pdf = FPDF(format="Letter")
    pdf.set_creation_date(__import__("datetime").datetime(2026, 11, 1))
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 7, cust_name.upper(), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 5, "REQUEST FOR QUOTATION", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"RFQ No: {rfq_no}    Date: 2026-11-{rng.randint(2, 27):02d}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Buyer: {who}  ({who.split()[0].lower()}@{domain})", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    widths = [12, 14, 14, 46, 110]
    pdf.set_font("Courier", "B", 8)
    for w, h in zip(widths, ["Line", "Qty", "UOM", "Item / Part No.", "Description"]):
        pdf.cell(w, 5, h)
    pdf.ln(5)
    pdf.set_font("Courier", size=8)
    gold = []
    for i, it in enumerate(items, 1):
        q, _ = _qty(rng, it["uom"])
        pn, desc = it["pn"][:22], it["desc"][:64]
        for w, v in zip(widths, [str(i), str(q), it["uom"], pn, desc]):
            pdf.cell(w, 5, v)
        pdf.ln(5)
        gold.append(GoldItem(i, q, it["uom"], f"{pn} {desc}".strip(), it["sku"], it["mode"]))
    pdf.ln(4)
    pdf.set_font("Helvetica", size=8)
    for note in rng.sample(NOISE_LINES, 2):
        pdf.cell(0, 4, note, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))
    return gold


def generate(out_dir: Path, n_docs: int = 150, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    products = build_catalog(rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_catalog(products, out_dir / "catalog.csv")
    (out_dir / "customers.json").write_text(json.dumps(
        [{"code": c, "name": n, "domain": d} for c, n, d, _ in CUSTOMERS], indent=2) + "\n")
    rfq_dir = out_dir / "rfqs"
    rfq_dir.mkdir(exist_ok=True)
    for old in rfq_dir.iterdir():
        old.unlink()

    favorites = {c: rng.sample(products, 25) for c, *_ in CUSTOMERS}
    cust_pn_maps: dict[str, dict] = {c: {} for c, *_ in CUSTOMERS}
    gold_rows = []
    for k in range(n_docs):
        code, name, domain, uses_cust = CUSTOMERS[k % len(CUSTOMERS)] if k < len(CUSTOMERS) else rng.choice(CUSTOMERS)
        rfq_no = f"{code}-{2600 + k}"
        items = _make_items(rng, products, code, favorites[code], cust_pn_maps[code], uses_cust)
        fmt = rng.choices(["pdf", "email_list", "email_prose", "email_table"], [0.35, 0.3, 0.2, 0.15])[0]
        doc_id = f"rfq_{k + 1:03d}"
        if fmt == "pdf":
            fname = f"{doc_id}.pdf"
            gold = _render_pdf(rng, items, name, domain, rfq_no, rfq_dir / fname)
        else:
            fname = f"{doc_id}.txt"
            body, gold = _render_email(rng, fmt, items, name, domain, rfq_no)
            (rfq_dir / fname).write_text(body, encoding="utf-8")
        gold_rows.append({"doc_id": doc_id, "file": f"rfqs/{fname}", "customer": code, "format": fmt,
                          "items": [g.__dict__ for g in gold]})
    with (out_dir / "gold.jsonl").open("w", encoding="utf-8") as fh:
        for row in gold_rows:
            fh.write(json.dumps(row) + "\n")
    n_items = sum(len(r["items"]) for r in gold_rows)
    n_nm = sum(1 for r in gold_rows for it in r["items"] if it["sku"] == "NO_MATCH")
    return {"skus": len(products), "docs": len(gold_rows), "items": n_items, "no_match": n_nm}
