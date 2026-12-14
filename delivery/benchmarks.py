"""Recompute the published comparisons from per-trial records without scientific packages."""

from collections import defaultdict
from pathlib import Path
from statistics import median
from math import isclose
import csv

from .core import _support, completion, minimax, optimum, switched

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "study"
TARGETS = {"CIFAR-10": "C10_192_133_524288", "CIFAR-100": "C100_448_203_524288"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def profiles(path):
    """Median per (block, codec), reserving the second half for evaluation."""
    samples = defaultdict(dict)
    sizes = {}
    for r in rows(path):
        key = (int(r["block"]), r["tag"])
        trial = int(r["trial"])
        require(trial not in samples[key], "Repeated timing")
        samples[key][trial] = int(r["decode_ns"])
        require(
            sizes.setdefault(key, int(r["bytes"])) == int(r["bytes"]),
            "File size changed",
        )
    blocks = max(i for i, _ in samples) + 1
    n = len(next(iter(samples.values())))
    fit = [{} for _ in range(blocks)]
    check = [{} for _ in range(blocks)]
    for (i, k), trials in samples.items():
        require(
            n % 2 == 0 and sorted(trials) == list(range(n)), "Incomplete timing rounds"
        )
        values = [trials[j] for j in range(n)]
        fit[i][k] = sizes[i, k], median(values[: n // 2])
        check[i][k] = sizes[i, k], median(values[n // 2 :])
    return fit, check


def results(all_profiles=False):
    """Fit one file per profile using 10 to 1000 Mbit/s, then check the frozen plan."""
    for base, suffix in [(STUDY, "_524288"), (STUDY / "replication", "_2097152")]:
        folder = base / "results"
        plans = {
            (r["stem"], r["policy"]): r
            for r in rows(folder / "plans.csv")
            if r["floor"] == "10"
        }
        for path in sorted(folder.glob(f"profile_*{suffix}.csv")):
            name = path.stem.removeprefix("profile_")
            if not all_profiles and name not in TARGETS.values():
                continue
            fit, test = profiles(path)
            fast, slow = 8, 800  # ns per byte at 1000 and 10 Mbit/s
            model = minimax(fit, fast, slow)
            adverse = switched(fast, slow, model.switch_byte)
            witness = completion(fit, model.plan, adverse) - optimum(fit, adverse)[0]
            require(
                isclose(witness, model.regret, abs_tol=1e-5), name + " witness failed"
            )
            smallest = tuple(min(opts, key=opts.get) for opts in fit)
            support = _support(test, fast, slow)
            out = []
            for tag, plan in [("Bytes", smallest), ("Robust", model.plan)]:
                record = plans[name, tag]
                require(plan == tuple(record["plan"].split()), name + " plan changed")
                regret = completion(test, plan, support) / 1e6
                require(
                    isclose(regret, float(record["check_regret_ms"]), abs_tol=1e-7),
                    name + " check regret changed",
                )
                out.append(regret)
            yield name, len(fit), *out, 100 * (1 - out[1] / out[0]) if out[0] else None


def evidence():
    """Read success counts directly. Cache comparisons give each log the same weight."""
    base = STUDY / "replication/results"
    data = rows(base / "driving_ceiling.csv")
    n = sum(int(r["n"]) for r in data)
    missed = sum(int(r["n"]) - int(r["Bytes"]) for r in data)
    recovered = sum(int(r["Oracle"]) - int(r["Bytes"]) for r in data)
    require((n, missed, recovered) == (5395521, 4516090, 471), "Driving counts changed")
    print(
        f"Driving replay   {n:,} requests | {missed:,} misses | {recovered} recoverable"
    )
    raw = rows(base / "external_sessions.csv")
    for task, target in [("CIFAR", 5.13), ("Large", 9.60)]:
        subset = [
            r
            for r in raw
            if r["task"] == task and r["source"] == "Driving" and r["pct"] == "10"
        ]

        def miss(policy):
            v = [float(r["miss_pct"]) for r in subset if r["policy"] == policy]
            require(len(v) == 11, "Expected eleven driving logs")
            return sum(v) / len(v)

        gain = miss("Whole") - miss("Multi")
        require(
            round(gain, 2) == target
            and miss("Multi") == miss("One") == miss("Smallest"),
            "Cache result changed",
        )
        print(f"{task:<14}  {gain:.2f} pp fewer misses than whole files at 10% storage")
    for task, expected in [
        ("10", (217.00, 126.91, 88.28)),
        ("100", (331.36, 254.87, 82.40)),
    ]:
        trials = rows(STUDY / f"mobile/raw/mobile{task}.csv")
        require(
            len(trials) == (100 if task == "10" else 80)
            and all(float(r["total_ms"]) <= 500 for r in trials),
            "Phone trials changed",
        )

        def series(policy):
            v = {
                int(r["round"]): float(r["total_ms"])
                for r in trials
                if r["policy"] == policy and int(r["rate"]) == 100
            }
            return [v[i] for i in range(10)]

        base_ms, cache_ms = series("Bytes"), series("Prefix1MiB")
        nums = (
            median(base_ms),
            median(cache_ms),
            median([a - b for a, b in zip(base_ms, cache_ms)]),
        )
        require(tuple(round(n, 2) for n in nums) == expected, "Phone medians changed")
        print(
            f"Android {task:<7} {nums[0]:.2f} to {nums[1]:.2f} ms | paired saving {nums[2]:.2f} ms"
        )
