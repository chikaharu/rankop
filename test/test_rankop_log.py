"""Tests for rankop_log (log-space rank-1 operator algebra).

Run: python3 test/test_rankop_log.py   (requires numpy)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import rankop_log as rl


def close(a, b, tol=1e-9):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < tol


def main():
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = rng.normal(size=8)
        v = rng.normal(size=8)
        x = rng.normal(size=8)
        alpha = float(rng.normal())
        op = rl.Op.from_uv(alpha, u, v)
        T = alpha * np.outer(u, v)
        for n in (1, 2, 3, 5):
            y = rl.apply_to_vector(op.power(n), u, v, x)
            yd = np.linalg.matrix_power(T, n) @ x
            assert close(y, yd, 1e-8), (n, y, yd)
            ls = op.power(n).log_sigma()
            ld = math.log(np.linalg.norm(np.linalg.matrix_power(T, n)))
            assert abs(ls - ld) < 1e-9, (n, ls, ld)

    # inner = 0: alive once, dead from the second power on (nilpotent).
    u = np.array([1.0, 0.0])
    v = np.array([0.0, 1.0])
    x = np.array([3.0, 4.0])
    op = rl.Op.from_uv(2.0, u, v)
    assert close(rl.apply_to_vector(op, u, v, x), [8.0, 0.0])
    assert op.power(2).is_dead()
    assert close(rl.apply_to_vector(op.power(2), u, v, x), [0.0, 0.0])

    # alpha = 0 is dead at every power.
    assert rl.Op.from_uv(0.0, u, v).is_dead()

    # Ranking by log sigma puts dead operators last.
    ops = [rl.Op.from_uv(0.0, u, v), rl.Op.from_uv(3.0, u, u)]
    ranked = rl.rank_ops_by_log_sigma(ops)
    assert ranked[0][0] == 1 and ranked[-1][0] == 0

    print("test_rankop_log: all passed")


if __name__ == "__main__":
    main()
