from rfqmatch.extract import LineItem
from rfqmatch.match import NO_MATCH, AliasStore, Flags, Matcher


def item(text, pns=None):
    from rfqmatch.normalize import is_pn_like
    return LineItem(1, 10, "EA", text, pns if pns is not None else [t for t in text.split() if is_pn_like(t)])


def test_exact_part_number_with_noisy_separators(small_catalog):
    m = Matcher(small_catalog)
    for text in ["hb061624s6", "HB/0616/24/S6 hex bolt", "ACM HB-0616-24-S6"]:
        r = m.match(item(text), None)
        assert r.prediction == "SKU-1", text
        assert "exact_pn" in r.candidates[0].via


def test_part_number_written_with_spaces_is_found(small_catalog):
    r = Matcher(small_catalog).match(item("HB 0616 24 S6 3/8-16 x 1-1/2 hex bolt 316SS", []), None)
    assert r.prediction == "SKU-1"


def test_fuzzy_part_number_catches_a_typo(small_catalog):
    r = Matcher(small_catalog).match(item("HB-O616-24-S6 3/8-16 x 1.5 hex bolt SS316"), None)
    assert r.prediction == "SKU-1"
    assert "fuzzy_pn" in r.candidates[0].via


def test_description_only_uses_attributes_to_pick_between_near_duplicates(small_catalog):
    m = Matcher(small_catalog)
    assert m.match(item('3/8-16 x 1-1/2" HHCS 304 stainless'), None).prediction == "SKU-2"
    assert m.match(item('3/8-16 x 1-1/2" HHCS 316SS'), None).prediction == "SKU-1"
    assert m.match(item("1in brass ball valve threaded"), None).prediction == "SKU-6"


def test_size_conflict_is_filtered_out_and_becomes_no_match(small_catalog):
    r = Matcher(small_catalog).match(item("7/8-9 x 3 hex bolt 316 SS"), None)
    assert r.prediction == NO_MATCH


def test_missing_material_leaves_two_candidates_with_a_small_margin(small_catalog):
    r = Matcher(small_catalog).match(item("1 in ball valve NPT"), None)
    top2 = {c.sku for c in r.candidates[:2]}
    assert top2 == {"SKU-5", "SKU-6"}
    assert r.confidence < 0.6


def test_ablation_flags_turn_retrievers_off(small_catalog):
    exact_only = Matcher(small_catalog, Flags(fuzzy_pn=False, text=False, attrs=False, aliases=False))
    assert exact_only.match(item("3/8-16 x 1-1/2 hex bolt 316SS"), None).prediction == NO_MATCH
    assert exact_only.match(item("HB-0616-24-S6"), None).prediction == "SKU-1"


def test_alias_store_is_customer_scoped(small_catalog):
    store = AliasStore()
    assert store.add("HOL", "HOL-12345", "SKU-5")
    m = Matcher(small_catalog, aliases=store)
    assert m.match(item("HOL-12345 ball valve 1in"), "HOL").prediction == "SKU-5"
    other = m.match(item("HOL-12345 ball valve 1in"), "BRW")
    assert "alias" not in other.candidates[0].via
