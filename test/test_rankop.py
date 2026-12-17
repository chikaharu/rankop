import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rankop import Link, anchor_inner, rank_by_anchor

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "data.json")))


def test_apply_and_nilpotent():
    for case in DATA["links"]:
        t = Link(case["a"], case["b"])
        assert list(t.apply(case["x"])) == case["apply"]
        if "nilpotent" in case:
            assert t.is_nilpotent() is case["nilpotent"]
        if "power_scalar_n3" in case:
            assert t.power_scalar(3) == case["power_scalar_n3"]


def test_power_collapses():
    t = Link([1, 2], [3, 4])
    x = [0.5, -1.0]
    once = t.apply(x)
    twice = t.apply(once)
    c = t.power_scalar(2)
    assert twice == tuple(c * v for v in once)


def test_compose_and_adjoint():
    t = Link([1, 0], [0, 1])
    s = Link([0, 1], [1, 0])
    assert t.compose(s).apply([3, 4]) == t.apply(s.apply([3, 4]))
    assert t.adjoint().apply([3, 4]) == (4.0, 0.0)


def test_log_norm():
    t = Link([3, 4], [1, 0])
    assert math.isclose(math.exp(t.log_norm()), 5.0)


def test_anchor_ranking_flips():
    a = DATA["anchors"]
    t = a["target"]
    c = a["candidates"]
    assert rank_by_anchor(t[:1], {k: v[:1] for k, v in c.items()}) == \
        [tuple(r) for r in a["anchor1_only"]]
    assert rank_by_anchor(t[1:], {k: v[1:] for k, v in c.items()}) == \
        [tuple(r) for r in a["anchor2_only"]]
    assert anchor_inner(t, c["A"]) == anchor_inner(t, c["B"]) == 1


if __name__ == "__main__":
    test_apply_and_nilpotent()
    test_power_collapses()
    test_compose_and_adjoint()
    test_log_norm()
    test_anchor_ranking_flips()
    print("all tests passed")
