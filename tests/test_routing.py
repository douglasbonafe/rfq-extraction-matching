from rfqmatch.extract import LineItem
from rfqmatch.match import NO_MATCH, AliasStore, Matcher, MatchResult, review_row, route


def _result(pred, conf):
    return MatchResult(LineItem(1, 5, "EA", "x"), None, pred, conf, [], "", {})


def test_route_auto_accepts_only_confident_sku_predictions():
    assert route(_result("SKU-1", 0.90), 0.8) == "auto_accept"
    assert route(_result("SKU-1", 0.80), 0.8) == "auto_accept"
    assert route(_result("SKU-1", 0.79), 0.8) == "review"


def test_no_match_always_goes_to_review():
    assert route(_result(NO_MATCH, 1.0), 0.5) == "review"


def test_ambiguous_line_is_routed_to_review_with_candidates(small_catalog):
    m = Matcher(small_catalog)
    r = m.match(LineItem(3, 12, "EA", "HOL-777 ball valve 1in NPT", ["HOL-777"], "src line"), "HOL")
    assert route(r, 0.6) == "review"
    row = review_row("rfq_x", r, m.by_sku)
    assert row["source_snippet"] == "src line"
    assert {c["sku"] for c in row["candidates"][:2]} == {"SKU-5", "SKU-6"}


def test_learned_alias_moves_the_same_line_to_auto_accept(small_catalog):
    line = LineItem(3, 12, "EA", "HOL-777 ball valve 1in NPT", ["HOL-777"])
    store = AliasStore()
    before = Matcher(small_catalog, aliases=store).match(line, "HOL")
    assert route(before, 0.6) == "review"
    store.add("HOL", "HOL-777", "SKU-6")  # the human picked the brass valve
    after = Matcher(small_catalog, aliases=store).match(line, "HOL")
    assert after.prediction == "SKU-6"
    assert route(after, 0.6) == "auto_accept"
