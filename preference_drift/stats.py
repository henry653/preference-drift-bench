"""Small statistics helpers (stdlib only, no scipy dependency).

Used for: Wilson confidence intervals on error rates, exact McNemar tests on
paired condition comparisons, and Cohen's kappa for judge-human agreement.
"""

from __future__ import annotations

import math


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%)."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact McNemar test (two-sided binomial) on discordant pair counts.

    n01: pairs where only the reference condition erred.
    n10: pairs where only the comparison condition erred.
    Returns the two-sided p-value under H0: both directions equally likely.
    """
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # P(X <= k) for X ~ Binomial(n, 0.5), doubled and capped at 1.
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa for two raters given a list of (label_a, label_b)."""
    if not pairs:
        return 0.0
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n

    labels = {label for pair in pairs for label in pair}
    expected = 0.0
    for label in labels:
        p_a = sum(1 for a, _ in pairs if a == label) / n
        p_b = sum(1 for _, b in pairs if b == label) / n
        expected += p_a * p_b

    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)
