"""Paired statistics for the benchmark: exact McNemar and seeded bootstrap intervals."""

from __future__ import annotations

from math import comb

import numpy as np

SEED = 20261125
RESAMPLES = 2000


def binom_tail(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2)."""
    return sum(comb(n, i) for i in range(max(k, 0), n + 1)) / 2**n


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar on paired booleans (a = subject, b = baseline). `p_greater` is the
    one-sided p for "a matches more often than b"; `p` is two-sided."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = min(1.0, 2 * binom_tail(max(only_a, only_b), n)) if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": p, "p_greater": binom_tail(only_a, n)}


def bootstrap_means(x: np.ndarray, seed: int = SEED, resamples: int = RESAMPLES) -> np.ndarray:
    """Means of `resamples` resamples (with replacement) of the positions in `x`. A fixed
    seed and length give the same index draws, so paired inputs are resampled alike."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (resamples, len(x)))
    return x[idx].mean(1)


def ci(x: np.ndarray, seed: int = SEED) -> list[float] | None:
    """Percentile 95% bootstrap interval of the mean; for paired data pass the differences."""
    if len(x) == 0:
        return None
    lo, hi = np.percentile(bootstrap_means(x, seed), [2.5, 97.5])
    return [float(lo), float(hi)]


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    """Wilson score 95% interval for k successes in n trials."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]
