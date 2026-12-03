from rfqmatch.normalize import extract_attrs, is_pn_like, normalize_pn, normalize_text, pn_keys, snap


def test_normalize_pn_strips_separators_and_case():
    assert normalize_pn("hb-0616 24/s6") == "HB061624S6"
    assert normalize_pn("HXB.375-16X2.00-316") == "HXB37516X200316"


def test_pn_keys_include_variant_without_manufacturer_prefix():
    assert pn_keys("ACM HB-0616-24-S6") == {"ACMHB061624S6", "HB061624S6"}
    assert pn_keys("DFS/EL90/08/BR") == {"DFSEL9008BR", "EL9008BR"}


def test_fractions_decimals_and_inch_marks_collapse_to_one_form():
    for text in ['1/2" brass 90 elbow', "0.5in brass 90 ell", '.50 BRS elbow 90', "1/2 in brass 90 deg ell"]:
        assert normalize_text(text).split() == ["0.5", "brass", "elbow90"] or set(
            normalize_text(text).split()) == {"0.5", "brass", "elbow90"}


def test_material_and_type_synonyms():
    assert normalize_text("HHCS S/S 316") == "hexbolt ss316"
    assert normalize_text("18-8 stainless SHCS") == "ss304 socketcapscrew"
    assert normalize_text("black iron swing check") == "cs checkvalve"


def test_typos_are_corrected_before_synonyms():
    assert "socketcapscrew" in normalize_text("sokcet head cap scrwe")
    assert "brass" in normalize_text("brss tee")


def test_part_number_tokens_are_not_part_of_the_description():
    assert is_pn_like("HB-0616-24-S6")
    assert not is_pn_like("316SS")
    assert not is_pn_like('1/2in-13')
    assert normalize_text("HB-0616-24-S6 hex bolt") == "hexbolt"


def test_extract_fastener_attributes():
    a = extract_attrs('3/8"-16 x 1 1/2 hex cap screw 316 stainless')
    assert a == {"type": "hex_bolt", "size": "0.375", "thread": "16", "length": "1.5", "material": "ss316"}


def test_unc_unf_maps_to_pitch_but_missing_pitch_is_not_assumed():
    assert extract_attrs("1/2 x 2 UNF hex bolt")["thread"] == "20"
    assert extract_attrs("1/2 x 2 UNC hex bolt")["thread"] == "13"
    assert "thread" not in extract_attrs("1/2 x 2 hex bolt")


def test_rounded_decimals_snap_to_nominal_sizes():
    assert snap(0.38) == "0.375"
    assert snap(0.62) == "0.625"
    assert snap(7.0) == "7"
    assert extract_attrs("0.38 flat washer grade 8")["size"] == "0.375"


def test_pipe_item_attributes():
    assert extract_attrs("1-1/4 in 316 SS full port ball valve socket weld") == {
        "size": "1.25", "material": "ss316", "type": "ball_valve", "end": "sw"}
