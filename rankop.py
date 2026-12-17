"""rankop: rank-1 operator (Link) arithmetic without materializing matrices.

A Link is an edge, not a point: for a pair (a, b) the operator is the
outer product T = b a^T.  Its action, powers, composition and adjoint
are all decided by inner products of the pair alone:

    T x   = b (a . x)          read by inner product, write along b
    T^n   = (a . b)^(n-1) T    powers collapse to a scalar
    T*    = a b^T              adjoint is the pair swapped

The operator itself is never built.  This is the same skeleton as the
kernel trick, where a feature map is never built and only inner
products are evaluated; here the unbuilt object is the operator.

Comparing objects that live in different spaces: give each object its
relations to a shared set of anchors, and take the inner product of
the relation lists.  The ranking then depends on the anchors chosen,
and that dependence stays visible in the formula instead of being
hidden inside a forced common space.

Standard library only.  Author: Tsukamoto Chikaharu.
"""

import math
from dataclasses import dataclass

__version__ = "0.1.0"
__all__ = ["Link", "anchor_inner", "rank_by_anchor"]


def _dot(u, v):
    if len(u) != len(v):
        raise ValueError("dimension mismatch: %d vs %d" % (len(u), len(v)))
    return sum(x * y for x, y in zip(u, v))


@dataclass(frozen=True)
class Link:
    """Rank-1 operator T = b a^T, stored as the pair (a, b) only."""

    a: tuple
    b: tuple

    def __post_init__(self):
        object.__setattr__(self, "a", tuple(float(x) for x in self.a))
        object.__setattr__(self, "b", tuple(float(x) for x in self.b))
        if len(self.a) != len(self.b):
            raise ValueError("a and b must share a dimension")

    @property
    def dim(self):
        return len(self.a)

    def gram(self):
        """The three numbers that decide everything: (a.a, a.b, b.b)."""
        return _dot(self.a, self.a), _dot(self.a, self.b), _dot(self.b, self.b)

    def apply(self, x):
        """T x = b (a . x).  The matrix is never materialized."""
        s = _dot(self.a, tuple(x))
        return tuple(s * bi for bi in self.b)

    def adjoint(self):
        """T* = a b^T: swap the pair."""
        return Link(self.b, self.a)

    def compose(self, other):
        """self after other: (b a^T)(d c^T) = (a . d) b c^T.

        Composition of two Links is one Link; the middle inner product
        becomes the scalar.  Chains collapse to a single edge.
        """
        s = _dot(self.a, other.b)
        return Link(other.a, tuple(s * bi for bi in self.b))

    def power_scalar(self, n):
        """Scalar c with T^n = c T, for n >= 1: c = (a . b)^(n-1).

        If a . b == 0 and n >= 2 the operator is nilpotent: it acts
        once, then dies.  The scalar is 0, but T itself is not zero.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        return _dot(self.a, self.b) ** (n - 1)

    def is_nilpotent(self):
        """True when T != 0 but T^2 == 0 (a . b == 0, pair nonzero)."""
        aa, ab, bb = self.gram()
        return ab == 0.0 and aa > 0.0 and bb > 0.0

    def log_norm(self):
        """log ||T||_F = log||a|| + log||b||, safe for extreme scales."""
        aa, _, bb = self.gram()
        if aa == 0.0 or bb == 0.0:
            return -math.inf
        return 0.5 * (math.log(aa) + math.log(bb))


def anchor_inner(x_relations, y_relations):
    """Inner product through shared anchors.

    x_relations[i] is x's relation to anchor i, likewise for y.  The
    objects themselves may live in different spaces; only their
    relations to the common anchors are compared.
    """
    return _dot(tuple(x_relations), tuple(y_relations))


def rank_by_anchor(target_relations, candidates):
    """Rank candidates by anchor inner product with the target.

    candidates maps a name to its relation list.  Returns a list of
    (name, score) sorted descending.  Change the anchor set and the
    ranking can flip; that dependence is the point, and it stays in
    the open because the anchors are explicit arguments.
    """
    scored = [(name, anchor_inner(target_relations, rel))
              for name, rel in candidates.items()]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored
