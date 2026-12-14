"""Reference implementation of ordered delivery, minimax regret and prefix placement.

Use one unit of time throughout a problem. A menu entry is (bytes, decode time).
Python integers and fractions.Fraction both work without floating point rounding.
"""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from math import inf, isfinite
from numbers import Integral
from typing import Callable, Mapping, Sequence

Mode = tuple[int, float]
Menu = Sequence[Mapping[str, Mode]]
Plan = tuple[str, ...]
Service = Callable[[int], float]


@dataclass(frozen=True)
class Solution:
    plan: Plan
    size: int
    regret: float
    switch_byte: int
    challenger: Plan


def _check(menu: Menu):
    if not menu or not all(menu):
        raise ValueError(
            "Each file needs at least one block and each block at least one mode"
        )
    for options in menu:
        for name, (size, cost) in options.items():
            if not isinstance(name, str) or not isinstance(size, Integral) or size <= 0:
                raise ValueError("Use named formats and positive integer byte counts")
            if not isfinite(cost) or cost < 0:
                raise ValueError("Decoder times must be finite and nonnegative")


def blocks(menu: Menu, plan: Plan):
    """Get ordered frame sizes and costs. Reject partial plans."""
    return [options[tag] for options, tag in zip(menu, plan, strict=True)]


def boundaries(menu: Menu, plan: Plan):
    sizes, costs = zip(*blocks(menu, plan))
    return list(accumulate(sizes)), list(accumulate(costs[::-1]))[::-1]


def completion(menu: Menu, plan: Plan, arrival: Service, cached: int = 0, overhead=0):
    """Finish the first prediction. Cached bytes still require decoding."""
    prefs, tails = boundaries(menu, plan)
    if not isinstance(cached, Integral) or not 0 <= cached <= prefs[-1]:
        raise ValueError("Cached bytes must be an integer within this file")
    if overhead < 0:
        raise ValueError("Overhead cannot be negative")
    return max(arrival(max(0, p - cached)) + s for p, s in zip(prefs, tails)) + overhead


def _pareto(rows):
    """Drop coordinates dominated in both bytes and finish time, preserving a witness."""
    best = inf
    for row in sorted(rows):
        if row[1] < best:
            best = row[1]
            yield row


def _forward(menu, boundary_cost):
    levels = [[(0, -inf, ())]]
    for opts in menu:
        candidates = (
            (p + b, max(f, boundary_cost(p + b)) + d, tags + (tag,))
            for p, f, tags in levels[-1]
            for tag, (b, d) in opts.items()
        )
        levels.append(list(_pareto(candidates)))
    return levels


def optimum(menu: Menu, arrival: Service):
    """Best (finish time, file) for a known nondecreasing service path."""
    _check(menu)
    _, finish, plan = min(_forward(menu, arrival)[-1], key=lambda row: (row[1], row[0]))
    return finish, plan


def _support(menu, fast, slow):
    """Construct H(x) by joining slow prefixes to fast suffixes, Section III."""
    prefixes = _forward(menu, lambda x: slow * x)
    suffixes = [[(0, -inf)]]
    for options in reversed(menu):
        candidates = (
            (d + s, fast * b + max(d + s, g))
            for s, g in suffixes[-1]
            for b, d in options.values()
        )
        suffixes.append(list(_pareto(candidates)))
    pairs = []
    for left, right in zip(prefixes, reversed(suffixes)):
        for p, f, _ in left:
            pairs = list(_pareto(pairs + [(f + s, fast * p + g) for s, g in right]))
    # Sorted nondominated pairs have increasing A and decreasing B.
    offsets = [a - b for a, b in pairs]

    def support(x):
        j = bisect_left(offsets, (slow - fast) * x)
        return max(
            fast * x - pairs[j - 1][1] if j else -inf,
            slow * x - pairs[j][0] if j < len(pairs) else -inf,
        )

    return support


def switched(fast, slow, cut):
    """Time in units per byte. Start at the slower slope, switch once at cut."""
    if not 0 <= fast <= slow or not isfinite(slow) or cut < 0:
        raise ValueError("Expected finite 0 <= fast <= slow and a nonnegative cut")
    return lambda x: fast * x + (slow - fast) * min(cut, x)


def minimax(menu: Menu, fast, slow) -> Solution:
    """Algorithm 1. Return the fixed file, its exact bound and the adverse path."""
    _check(menu)
    switched(fast, slow, 0)
    H = _support(menu, fast, slow)
    size, value, plan = min(_forward(menu, H)[-1], key=lambda row: (row[1], row[0]))
    prefs, tails = boundaries(menu, plan)
    cut = max(zip(prefs, tails), key=lambda pair: H(pair[0]) + pair[1])[0]
    _, other = optimum(menu, switched(fast, slow, cut))
    return Solution(plan, size, value, cut, other)


def prefix_needed(menu: Menu, plan: Plan, arrival: Service, deadline, overhead=0):
    """Smallest integral prefix for a fixed file, or None if even a local file fails.

    Binary search on the monotone feasibility test implements the integer version
    of Eq. (17). It avoids subtracting nearly equal interpolated capacity values.
    """
    lo, hi = 0, sum(size for size, _ in blocks(menu, plan))

    def meets(k):
        return completion(menu, plan, arrival, k, overhead) <= deadline

    if not meets(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if meets(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def audit(menu: Menu, plan: Plan, arrival: Service, deadline, overhead=0):
    """Algorithm 2. Can any plan hit? How many cached bytes does this plan need?"""
    _check(menu)
    lower = [
        {"best": (min(b for b, d in m.values()), min(d for b, d in m.values()))}
        for m in menu
    ]
    if completion(lower, ("best",) * len(menu), arrival, overhead=overhead) > deadline:
        possible = False
    elif completion(menu, plan, arrival, overhead=overhead) <= deadline:
        possible = True
    else:
        possible = optimum(menu, arrival)[0] + overhead <= deadline
    return possible, prefix_needed(menu, plan, arrival, deadline, overhead)


def allocate(utilities: Sequence[Sequence[float]], budget: int):
    """Eq. (18). Each row holds weighted utilities at 0, 1, ... units of storage."""
    if budget < 0 or not isinstance(budget, Integral):
        raise ValueError("Budget must be a nonnegative integer")
    best = [(0, ())] * (budget + 1)
    for row in utilities:
        if not row or any(not isfinite(v) for v in row):
            raise ValueError(
                "Each file needs finite utilities starting at zero storage"
            )
        new = []
        for cap in range(budget + 1):
            candidates = (
                (best[cap - j][0] + v, best[cap - j][1] + (j,))
                for j, v in enumerate(row[: cap + 1])
            )
            new.append(max(candidates, key=lambda x: x[0]))
        best = new
    return best[budget]
