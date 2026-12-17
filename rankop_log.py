"""
rankop: rank-1 operator log-algebra library.

A rank-1 operator on R^d has the form  T = alpha * u v^T  with u, v in R^d.

Key identities:
  T^n  = alpha^n * (v^T u)^(n-1) * u v^T
  ||T^n||_F = |alpha|^n * |v^T u|^(n-1) * ||u|| * ||v||

We track everything in log space to avoid over/underflow, with explicit
dead detection (alpha = 0 or v^T u = 0 for n >= 2).

This module is intentionally small, integer-friendly where possible, and
has no neural / ML dependencies.
"""

import math
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

INF = math.inf
LOG_F64_MAX = 700.0  # exp(700) ~= 1e304, safely below f64 max ~1.8e308


@dataclass
class Op:
    """A rank-1 operator T = alpha * u v^T, stored in log space.

    Attributes:
        log_alpha:    log|alpha|, or -inf if alpha == 0 (dead).
        sign_alpha:   sign of alpha in {-1, 0, +1}.
        log_inner:    log|v^T u|.
        sign_inner:   sign of v^T u.
        log_norm_u:   log||u||.
        log_norm_v:   log||v||.
        dim:          dimension d (for sanity / record only).
        n:            number of times this operator has been raised
                      (i.e., this represents T^n).
    """
    log_alpha: float
    sign_alpha: int
    log_inner: float
    sign_inner: int
    log_norm_u: float
    log_norm_v: float
    dim: int
    n: int = 1

    @classmethod
    def from_uv(cls, alpha: float, u: np.ndarray, v: np.ndarray) -> "Op":
        """Construct from raw alpha, u, v. Handles zeros."""
        if alpha == 0.0:
            return cls(
                log_alpha=-INF, sign_alpha=0,
                log_inner=-INF, sign_inner=0,
                log_norm_u=math.log(np.linalg.norm(u) + 1e-300),
                log_norm_v=math.log(np.linalg.norm(v) + 1e-300),
                dim=len(u), n=1,
            )

        inner = float(v @ u)
        norm_u = float(np.linalg.norm(u))
        norm_v = float(np.linalg.norm(v))

        log_alpha = math.log(abs(alpha))
        sign_alpha = 1 if alpha > 0 else -1

        if inner == 0.0:
            log_inner = -INF
            sign_inner = 0
        else:
            log_inner = math.log(abs(inner))
            sign_inner = 1 if inner > 0 else -1

        log_norm_u = math.log(norm_u) if norm_u > 0 else -INF
        log_norm_v = math.log(norm_v) if norm_v > 0 else -INF

        return cls(
            log_alpha=log_alpha, sign_alpha=sign_alpha,
            log_inner=log_inner, sign_inner=sign_inner,
            log_norm_u=log_norm_u, log_norm_v=log_norm_v,
            dim=len(u), n=1,
        )

    def is_dead(self) -> bool:
        """True if this operator (raised to its current power) is zero."""
        if self.sign_alpha == 0:
            return True
        if self.n > 1 and self.sign_inner == 0:
            return True
        return False

    def power(self, n: int) -> "Op":
        """Return T^n. If self.n != 1, raises self to additional power.

        For T^n = alpha^n * (v^T u)^(n-1) * u v^T, we have:
          log_alpha_pow_n = n * log_alpha   (in our log-space stored form)
          log_inner_pow_n_minus_1 = (n-1) * log_inner
        We can return a new Op that represents T^n by absorbing the (n-1)
        inner factor into a "log spectral norm" computation.

        Note: T^n is itself rank-1 with the same u, v but different scalar.
        We can encode it back as an Op with effective alpha' = alpha^n * inner^(n-1).
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        if self.is_dead():
            return Op(
                log_alpha=-INF, sign_alpha=0,
                log_inner=self.log_inner, sign_inner=self.sign_inner,
                log_norm_u=self.log_norm_u, log_norm_v=self.log_norm_v,
                dim=self.dim, n=n,
            )

        # New effective alpha = alpha^n * inner^(n-1)
        log_alpha_new = n * self.log_alpha
        sign_alpha_new = self.sign_alpha ** n
        if n > 1:
            if self.sign_inner == 0:
                # inner=0 and n>1 -> dead
                return Op(
                    log_alpha=-INF, sign_alpha=0,
                    log_inner=self.log_inner, sign_inner=self.sign_inner,
                    log_norm_u=self.log_norm_u, log_norm_v=self.log_norm_v,
                    dim=self.dim, n=n,
                )
            log_alpha_new += (n - 1) * self.log_inner
            sign_alpha_new *= self.sign_inner ** (n - 1)

        # T^n is still rank-1 in u, v with new alpha; inner is still v^T u
        # but for power-of-power semantics, we record n cumulatively.
        return Op(
            log_alpha=log_alpha_new, sign_alpha=sign_alpha_new,
            log_inner=self.log_inner, sign_inner=self.sign_inner,
            log_norm_u=self.log_norm_u, log_norm_v=self.log_norm_v,
            dim=self.dim, n=n,
        )

    def log_sigma(self) -> float:
        """log of the spectral norm (Frobenius norm for rank-1) of T (at current n=1)
        or T^n if power was applied.

        For T = alpha u v^T:
          ||T||_F = |alpha| * ||u|| * ||v||
        For T^n (after power(n)):
          log_alpha already absorbs alpha^n and inner^(n-1).
        """
        if self.sign_alpha == 0:
            return -INF
        return self.log_alpha + self.log_norm_u + self.log_norm_v

    def safe_sigma(self) -> float:
        """Materialize sigma if it fits in f64, else return inf or 0."""
        ls = self.log_sigma()
        if ls == -INF:
            return 0.0
        if ls > LOG_F64_MAX:
            return INF
        return math.exp(ls)


def apply_to_vector(op: Op, u: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply T^n to a vector x, where T = alpha u v^T at base (n=1) and
    op tracks the powered operator at current op.n.

    T^n x = alpha^n (v^T u)^(n-1) (v^T x) u

    For numerical safety we compute the scalar in log space and only at the
    end multiply by u, scaling u to avoid blowup.
    """
    if op.is_dead():
        return np.zeros_like(x)

    vTx = float(v @ x)
    if vTx == 0.0:
        return np.zeros_like(x)

    log_coef = op.log_alpha + math.log(abs(vTx))
    sign_coef = op.sign_alpha * (1 if vTx > 0 else -1)

    if log_coef > LOG_F64_MAX:
        # Overflow imminent; cap and return scaled u with a "watermark".
        coef = sign_coef * math.exp(LOG_F64_MAX)
    elif log_coef < -LOG_F64_MAX:
        coef = 0.0
    else:
        coef = sign_coef * math.exp(log_coef)

    return coef * u


def rank_ops_by_log_sigma(ops: List[Op]) -> List[Tuple[int, float]]:
    """Rank operators by their log_sigma, descending. Returns list of
    (original_index, log_sigma). Dead ops sorted to the bottom."""
    paired = [(i, op.log_sigma()) for i, op in enumerate(ops)]
    paired.sort(key=lambda t: t[1], reverse=True)
    return paired
