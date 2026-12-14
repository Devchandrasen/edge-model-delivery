"""Run from a checkout with python -m delivery."""

import argparse
import json
from pathlib import Path
from .core import audit, completion, minimax, optimum, switched
from .benchmarks import ROOT, evidence, results


def demo(path):
    spec = json.loads(Path(path).read_text(encoding="utf8"))
    menu = spec["blocks"]
    selected = tuple(spec["plan"])
    arrival = switched(spec["fast"], spec["slow"], spec["cut"])
    budget = spec["deadline"]
    overhead = spec.get("overhead", 0)
    result = minimax(menu, spec["fast"], spec["slow"])
    hit, cache = audit(menu, selected, arrival, budget, overhead)
    best, competitor = optimum(menu, arrival)
    print(
        f"Selected      {' '.join(selected)} | finish {completion(menu, selected, arrival, overhead=overhead)} | deadline {budget}"
    )
    print(
        f"Known path    {' '.join(competitor)} | finish {best + overhead} | feasible {hit}"
    )
    print(
        f"Minimax       {' '.join(result.plan)} | maximum regret {result.regret} | witness at byte {result.switch_byte}"
    )
    if cache is None:
        print("Even a complete local file misses the deadline.")
    else:
        print(
            f"Prefix        {cache} bytes | finish {completion(menu, selected, arrival, cache, overhead)}"
        )
        if cache:
            print(
                f"One byte less {cache - 1} bytes | finish {completion(menu, selected, arrival, cache - 1, overhead)}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Ordered block delivery and deadline tests"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    d = sub.add_parser("demo", help="Solve Figure 1 or a custom JSON problem")
    d.add_argument(
        "path", nargs="?", type=Path, default=ROOT / "examples/three-blocks.json"
    )
    r = sub.add_parser(
        "replay", help="Refit frozen timing profiles and recompute check regret"
    )
    r.add_argument("--all", action="store_true", help="Use all 12 primary profiles")
    sub.add_parser(
        "verify", help="Recalculate driving, caching and Android comparisons"
    )
    args = parser.parse_args()
    if args.action == "demo":
        demo(args.path)
    elif args.action == "verify":
        evidence()
    else:
        print(f"{'Profile':<25} Blocks  Bytes (ms)   Robust (ms)    Change")
        for name, n, b, r, delta in results(args.all):
            change = f"{delta:.1f}%" if delta is not None else "n/a"
            print(f"{name:<25} {n:>4}    {b:>9.4f}   {r:>10.4f}   {change:>8}")
        print(
            "Values are maximum regret on check rounds. Change is the relative reduction."
        )


if __name__ == "__main__":
    main()
