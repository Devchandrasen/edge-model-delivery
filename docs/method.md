[Overview](../README.md) · [Run the experiments](replication.md) · [Sources](sources.md)

# From an ordered file to a deadline

A file contains one encoded frame for each block, in delivery order. The decoder starts a block only after its last byte arrives and the preceding block finishes. The link can deliver the next frame while the decoder is busy. Each choice must recover the same model values.

## Work through Figure 1

Run this example from the repository root with Python 3.10 or later.

```python
import json
from pathlib import Path
from delivery import allocate, audit, completion, minimax, optimum, switched

case = json.loads(Path("examples/three-blocks.json").read_text())
menu = case["blocks"]
plan = tuple(case["plan"])
arrival = switched(case["fast"], case["slow"], case["cut"])

assert completion(menu, plan, arrival) == 466
assert optimum(menu, arrival) == (348, ("0", "0", "1"))
assert audit(menu, plan, arrival, 400) == (True, 7)
assert completion(menu, plan, arrival, cached=6) == 406
assert completion(menu, plan, arrival, cached=7) == 396

robust = minimax(menu, fast=1, slow=10)
assert robust.plan == ("1", "0", "1") and robust.regret == 82
worst = switched(1, 10, robust.switch_byte)
assert completion(menu, robust.plan, worst) - optimum(menu, worst)[0] == 82
```

| Input | Meaning |
| :--- | :--- |
| `blocks` | An ordered list of menus. Each key names a format and each value gives its positive integer byte count and nonnegative decoding time. |
| `plan` | One format key per block. The example uses three single character keys. |
| `slow`, `fast` | Upper and lower bounds on **time per byte**. At 100 Mbit/s the slope is 80 ns per byte. |
| `cut` | Number of transferred bytes at the slow slope before switching to the fast slope. |
| `deadline` | Latest acceptable finish, in the same time unit as decoding. An exact tie counts as a hit. |

### Why one more byte matters

Let $P_i$ be the cumulative bytes through block $i$, $S_i$ the remaining decoding time including block $i$, and $A(x)$ the time at which $x$ bytes have arrived. Set $A(0)=0$. A cached prefix of $c$ bytes and fixed overhead $h$ give the completion time

$$
T(c)=h+\max_i\left[A\big(\max(0,P_i-c)\big)+S_i\right].
$$

For file **110** the three cumulative sizes are 13, 33 and 40. The second boundary contributes 330 + 74 + 62 = 466. Storing seven bytes changes that sum to 260 + 74 + 62 = 396. The cached bytes still need decoding.

## Choose a file before observing service

[Algorithm 1](../delivery/core.py) minimizes the largest difference in finish time between a fixed file and the best file on the same path. The solver constructs a support function by joining slow prefixes to fast suffixes. It discards dominated states and runs a forward dynamic program over the retained pairs. The solution includes a switch position and a competing file that witness the bound. The number of nondominated states depends on the menu. Large frontiers can be expensive.

The guarantee assumes bounded slopes and a single ordered decoder. For a measured path with outages use `optimum` or `audit` with its nondecreasing arrival function. The bounded slope guarantee does not cover an arbitrarily long outage.

## Decide whether to store bytes

[Algorithm 2](../delivery/core.py) answers two questions. Can any encoding meet the deadline without storage? What is the smallest prefix that lets the specified file meet it? The latter is `None` if even a fully cached file misses. The reference code uses integer binary search to avoid rounding a boundary.

For several files, specify the expected number or weight of hits at each integer storage level. Row positions represent zero, one, two and so on in a common unit. The solver returns the best total and a tuple of per-file allocations.

```python
from delivery import allocate
assert allocate([[0, 5, 6], [0, 4, 7]], budget=2) == (9, (1, 1))
```

The [tests](../tests/test_delivery.py) compare the solver against direct enumeration. The [interactive example](../lab/index.html) also enumerates the tiny menu so each competing plan is visible.
