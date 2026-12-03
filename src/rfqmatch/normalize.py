"""Part-number and description normalization, plus attribute extraction.

Everything here is deterministic and rule-based. The same normalizer runs on
catalog descriptions and on customer text so both land in one vocabulary.
"""

from __future__ import annotations

import re
from functools import lru_cache

from rapidfuzz.distance import OSA

KNOWN_PREFIXES = ("ACM", "NRL", "DFS", "KST", "PV")
UNC = {"0.25": "20", "0.3125": "18", "0.375": "16", "0.5": "13", "0.625": "11", "0.75": "10", "0.875": "9"}
UNF = {"0.25": "28", "0.375": "24", "0.5": "20"}

# Phrase -> canonical token. Longer phrases are applied first.
SYNONYMS: dict[str, str] = {
    # materials
    "316 stainless": "ss316", "stainless 316": "ss316", "316ss": "ss316", "ss316": "ss316", "316 ss": "ss316",
    "ss 316": "ss316", "stainless steel 316": "ss316",
    "304 stainless": "ss304", "stainless 304": "ss304", "304ss": "ss304", "ss304": "ss304", "304 ss": "ss304",
    "ss 304": "ss304", "18-8 stainless": "ss304", "18-8": "ss304",
    "steel zinc plated": "zinc", "zinc plated steel": "zinc", "zinc plated": "zinc", "zp": "zinc", "zinc": "zinc",
    "grade 8 steel": "gr8", "grade 8": "gr8", "gr8": "gr8", "gr. 8": "gr8", "gr 8": "gr8",
    "brass": "brass", "brs": "brass", "lead free brass": "brass",
    "carbon steel": "cs", "black iron": "cs", "cs": "cs", "c/s": "cs",
    "titanium": "titanium", "pvc": "pvc",
    # fastener types
    "socket head cap screw": "socketcapscrew", "socket hd cap screw": "socketcapscrew", "shcs": "socketcapscrew",
    "socket cap screw": "socketcapscrew", "allen cap screw": "socketcapscrew",
    "hex head cap screw": "hexbolt", "hex cap screw": "hexbolt", "hhcs": "hexbolt", "hex head bolt": "hexbolt",
    "bolt hex": "hexbolt", "hex bolt": "hexbolt",
    "finished hex nut": "hexnut", "hex nut": "hexnut", "nut hex": "hexnut",
    "uss flat washer": "flatwasher", "flat washer": "flatwasher", "washer flat": "flatwasher",
    # fittings
    "90 degree elbow": "elbow90", "90 deg elbow": "elbow90", "90 deg ell": "elbow90", "90 elbow": "elbow90",
    "90 ell": "elbow90", "elbow 90": "elbow90",
    "45 degree elbow": "elbow45", "45 deg elbow": "elbow45", "45 deg ell": "elbow45", "45 elbow": "elbow45",
    "45 ell": "elbow45", "elbow 45": "elbow45",
    "equal tee": "tee", "straight tee": "tee", "tee": "tee",
    "full coupling": "coupling", "coupling": "coupling", "cplg": "coupling",
    "close hex nipple": "hexnipple", "hex nipple": "hexnipple", "hex nip": "hexnipple",
    "pipe cap": "cap", "end cap": "cap", "cap": "cap",
    # valves
    "full port ball valve": "ballvalve", "2-pc ball valve": "ballvalve", "ball valve": "ballvalve", "bv": "ballvalve",
    "gate valve": "gatevalve", "gate vlv": "gatevalve", "gv": "gatevalve",
    "swing check valve": "checkvalve", "check valve": "checkvalve", "swing check": "checkvalve",
    "chk valve": "checkvalve",
    # ends
    "socket weld": "sw", "s/w": "sw", "sw": "sw", "fnpt": "npt", "threaded": "npt", "npt": "npt",
}

TYPE_TOKENS = {
    "hexbolt": "hex_bolt", "socketcapscrew": "socket_cap_screw", "hexnut": "hex_nut", "flatwasher": "flat_washer",
    "elbow90": "elbow_90", "elbow45": "elbow_45", "tee": "tee", "coupling": "coupling", "hexnipple": "hex_nipple",
    "cap": "cap", "ballvalve": "ball_valve", "gatevalve": "gate_valve", "checkvalve": "check_valve",
}
MATERIAL_TOKENS = {"ss316": "ss316", "ss304": "ss304", "zinc": "zinc_steel", "gr8": "gr8_steel", "brass": "brass",
                   "cs": "carbon_steel", "titanium": "titanium", "pvc": "pvc"}
END_TOKENS = {"npt": "npt", "sw": "sw"}
FASTENER_TYPES = {"hex_bolt", "socket_cap_screw", "hex_nut", "flat_washer"}

# Words used for typo correction (alphabetic words of 4+ letters).
_VOCAB = sorted({w for phrase in SYNONYMS for w in phrase.split() if w.isalpha() and len(w) >= 4}
                | {"nipple", "valve", "elbow", "stainless", "screw", "socket", "washer", "plated", "coupling",
                   "allen", "close", "head", "bolt", "steel", "metric", "class", "tape", "gloves"})
_STOP = {"from", "with", "each", "also", "need", "same", "size", "please", "half", "item", "both", "only"}

# Standard nominal values used to snap rounded decimals (0.38 -> 0.375).
STANDARD_SIZES = (0.25, 0.3125, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

_MATERIALISH = re.compile(r"^(?:ss\d{3}|\d{3}ss|gr\.?8|18-8)$", re.I)


def normalize_pn(s: str) -> str:
    """Upper-case and keep only letters and digits: 'hb-0616 24/s6' -> 'HB061624S6'."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def pn_keys(s: str) -> set[str]:
    """Normalized PN plus the variant with a leading manufacturer prefix removed."""
    n = normalize_pn(s)
    keys = {n} if n else set()
    for pre in KNOWN_PREFIXES:
        if n.startswith(pre) and len(n) > len(pre) + 3:
            keys.add(n[len(pre):])
    return keys


def is_dimension(token: str) -> bool:
    """'1/2in-13', '.375\"', '3/8IN-16', '40mm' are dimensions, not part numbers."""
    t = re.sub(r"(?i)in|mm|\"|''|”", "", token.strip(",.;:()[]"))
    return bool(t) and re.fullmatch(r"[\d./\-x]+", t, re.I) is not None


def snap(value: float, tol: float = 0.02) -> str:
    best = min(STANDARD_SIZES, key=lambda v: abs(v - value))
    return f"{best:g}" if abs(best - value) <= tol else f"{value:g}"


def is_pn_like(token: str) -> bool:
    """A token that looks like a part number: has letters and digits, is not a dimension or a material."""
    t = token.strip(",.;:()[]")
    if len(normalize_pn(t)) < 5:
        return False
    if is_dimension(t) or _MATERIALISH.match(t):
        return False
    has_d = any(c.isdigit() for c in t)
    has_a = any(c.isalpha() for c in t)
    return has_d and has_a


def _to_decimal(m: re.Match) -> str:
    whole = int(m.group(1)) if m.group(1) else 0
    val = whole + int(m.group(2)) / int(m.group(3))
    return f"{val:g}"


def _canon_number(m: re.Match) -> str:
    return f"{float(m.group(0)):g}"


@lru_cache(maxsize=4096)
def _fix_typo(word: str) -> str:
    """Correct one-edit typos (two for long words), transpositions included: 'sokcet' -> 'socket'."""
    if len(word) < 4 or not word.isalpha() or word in _VOCAB or word in _STOP:
        return word
    limit = 1 if len(word) <= 6 else 2
    scored = sorted((OSA.distance(word, v), v) for v in _VOCAB if abs(len(v) - len(word)) <= limit)
    if scored and scored[0][0] <= limit and (len(scored) == 1 or scored[1][0] > scored[0][0]):
        return scored[0][1]
    return word


def normalize_text(text: str) -> str:
    """Description text -> canonical token string. Part-number-like tokens are removed."""
    s = text.lower().replace("”", '"').replace("°", " ")
    tokens = [t for t in re.split(r"\s+", s) if t and not is_pn_like(t)]
    s = " ".join(tokens)
    s = s.replace("s/s", "ss").replace("c/s", "cs")
    s = re.sub(r"[(),;:]", " ", s)
    # mixed fractions 1-1/2, 1 1/2 ; then simple fractions 3/8
    s = re.sub(r"\b(\d+)[- ](\d+)/(\d+)", _to_decimal, s)
    s = re.sub(r"(?<![\d.])()(\d+)/(\d+)", lambda m: f"{int(m.group(2)) / int(m.group(3)):g}", s)
    # numbers: .5 -> 0.5, 1.50 -> 1.5, 2.00 -> 2
    s = re.sub(r"(?<![\d])\.(\d+)", r"0.\1", s)
    s = re.sub(r"\d+\.\d+|\d+", _canon_number, s)
    # inch marks and units glued to numbers
    s = re.sub(r"(\d)\s*(?:\"|''|inch(?:es)?\b|in\b)", r"\1 ", s)
    s = re.sub(r"\b(?:inch|in)\b\.?", " ", s)
    s = s.replace('"', " ")
    s = re.sub(r"\s+x\s*", " x ", s)
    s = re.sub(r"(\d)x(\d)", r"\1 x \2", s)
    words = [_fix_typo(w) for w in s.split()]
    s = " " + " ".join(words) + " "
    for phrase in sorted(SYNONYMS, key=len, reverse=True):
        s = re.sub(rf"(?<![\w]){re.escape(phrase)}(?![\w])", f" {SYNONYMS[phrase]} ", s)
    s = re.sub(r"[.]\s", " ", s)
    return " ".join(s.split())


def extract_attrs(text: str, normalized: str | None = None) -> dict[str, str]:
    """Pull structured attributes (type, size, thread, length, material, end) from free text."""
    n = normalized if normalized is not None else normalize_text(text)
    toks = n.split()
    attrs: dict[str, str] = {}
    for t in toks:
        if t in TYPE_TOKENS and "type" not in attrs:
            attrs["type"] = TYPE_TOKENS[t]
        elif t in MATERIAL_TOKENS and "material" not in attrs:
            attrs["material"] = MATERIAL_TOKENS[t]
        elif t in END_TOKENS and "end" not in attrs:
            attrs["end"] = END_TOKENS[t]
    if attrs.get("type") in FASTENER_TYPES:
        m = re.search(r"(?<![\w.])(\d*\.?\d+)\s*-\s*(\d{1,2})(?![\d.])", n)
        if m:
            attrs["size"], attrs["thread"] = snap(float(m.group(1))), m.group(2)
        else:
            m = re.search(r"(?<![\w.])(\d*\.\d+|\d+)(?![\w.])", n)
            if m:
                attrs["size"] = snap(float(m.group(1)))
        # thread series stated as UNC/UNF without a pitch number; never assumed when absent
        if "thread" not in attrs and "size" in attrs:
            if re.search(r"\bunf\b", n) and attrs["size"] in UNF:
                attrs["thread"] = UNF[attrs["size"]]
            elif re.search(r"\bunc\b", n) and attrs["size"] in UNC:
                attrs["thread"] = UNC[attrs["size"]]
        m = re.search(r"\bx\s*(\d*\.?\d+)", n)
        if m and attrs["type"] in ("hex_bolt", "socket_cap_screw"):
            attrs["length"] = snap(float(m.group(1)))
    else:
        m = re.search(r"(?<![\w.])(\d*\.\d+|\d+)(?![\w.])", n)
        if m:
            attrs["size"] = snap(float(m.group(1)))
    return attrs
