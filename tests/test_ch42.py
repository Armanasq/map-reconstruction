"""Chapter 42: how the ledger reads a record."""
from labs.ch42.ledger import EXPECTED, checks, plain_checks, results_page


def test_a_check_fails_if_any_instance_fails():
    r = dict(cams=dict(a=dict(K1=dict(PASS=False)), b=dict(K1=dict(PASS=True))), table=dict(PASS=True), X1=dict(PASS="yes"))
    assert checks(r, {}) == dict(K1=False)


def test_checks_stored_as_bare_booleans_are_read_apart():
    r = dict(rows=[dict(S1=True, S2=True), dict(S1=True, S2=False)], PASS=False, K1=dict(PASS=True), smoke=True)      # Chapter 2's sphere record
    assert checks(r, {}) == dict(K1=True) and plain_checks(r, {}) == dict(S1=True, S2=False)


def test_the_hand_list_and_the_results_page_name_the_same_failures():
    assert {ch: sorted(names) for ch, names in EXPECTED.items()} == results_page()
