![Edge Model Delivery. A 7 byte prefix moves completion from 466 to 396, meeting a deadline of 400.](assets/cover.svg)

# Edge Model Delivery

**When can compression save a deadline?** A smaller file can arrive first and still lose time in the decoder. This repository implements the algorithms and experiments from *When Can Compression Save a Deadline? Regret and Caching in Edge Model Delivery*.

[Download v1.0.0](https://github.com/Devchandrasen/edge-model-delivery/archive/refs/tags/v1.0.0.zip) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Interactive lab](#interactive-lab) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Algorithms](docs/method.md) &nbsp;·&nbsp; [Replication guide](docs/replication.md)

## Quick start

Use Python 3.10 or later. The reference solver, archived profile replay and tests run with the standard library. All three work offline after cloning.

```sh
git clone https://github.com/Devchandrasen/edge-model-delivery.git
cd edge-model-delivery
python -m delivery demo
python -m delivery replay --all
python -m delivery verify
python -m unittest discover -s tests -v
```

The demo starts with plan **110** from Fig. 1. At byte 33 the link speeds up. The second block arrives at time 330. Decoding it and the final block takes another 136 units.

| What changes? | Finish time | Deadline of 400 |
| :--- | ---: | :--- |
| Keep the original file | 466 | Miss |
| Cache its first 6 bytes | 406 | Miss |
| **Cache its first 7 bytes** | **396** | **Hit** |
| Know this particular path in advance and choose 001 | 348 | Hit |

For an unknown path the solver chooses **101**. Its maximum regret is **82** time units. The best file on a particular path and the most robust file answer different questions.

## Interactive lab

[Download the standalone lab](https://github.com/Devchandrasen/edge-model-delivery/releases/download/v1.0.0/Deadline_Lab.html) and open it in a browser. The same file is in [lab/index.html](lab/index.html). Change the file, switch position, cache size or deadline. The lab enumerates all eight encodings and shows transfer and decoder overlap. The example uses illustrative time units.

To solve a different problem, edit a copy of [three-blocks.json](examples/three-blocks.json) and run `python -m delivery demo my-file.json`. The [method notes](docs/method.md) explain the fields and the Python API.

## Results

### How much can the file choice change?

The replay refits a file on the first half of the measured timings and scores that same file on the second half. The values below are **maximum excess time relative to an informed encoder**. A 46.8% reduction in regret does not imply a 46.8% reduction in latency.

| Profile | Smallest file | Minimax file | Regret reduction |
| :--- | ---: | ---: | ---: |
| ResNet-18 · CIFAR-10 | 17.397 ms | **9.257 ms** | 46.8% |
| ResNet-18 · CIFAR-100 | 10.375 ms | **5.661 ms** | 45.4% |

The policy fitted at just two endpoint rates selected the same formats as the exact solver on **11 of 12** primary profiles. On the remaining profile only the first block changed. [Inspect the original plans](study/results/plans.csv).

### Which deadlines could have been saved?

In the US driving replay the smallest files missed 4,516,090 of 5,395,521 requests. Allowing a different mix of formats for each request recovered **471** of those misses. The replay uses 11 driving logs with overlapping starts.

| Storage at 10% of each catalog | Complete files only | Flexible prefixes | Fewer misses |
| :--- | ---: | ---: | ---: |
| Six CIFAR files · 500 ms | 69.99% | **64.85%** | 5.13 pp |
| Three larger files · 5 s | 84.82% | **75.22%** | 9.60 pp |

Differences use unrounded rates with equal weight per log. At this budget, allowing one partial file and filling the smallest files first both matched unrestricted placement. [Per-log measurements](study/replication/results/external_sessions.csv) · [Encoding ceiling](study/replication/results/driving_ceiling.csv)

### What happened on the phone?

![Median transfer through first inference. At 100 Mbit/s the cached prefix reduced CIFAR-10 latency from 217.00 to 126.91 ms and CIFAR-100 from 331.36 to 254.87 ms.](assets/phone.svg)

The phone ran an ARM64 decoder and ONNX Runtime on one CPU thread with a resident graph. A local socket paced transfers at 100 and 1,000 Mbit/s. USB staged the fixtures. These measurements exclude live radio service and graph creation. All **180** requests met 500 ms. Zstandard level 19 was fastest without a cache at the higher rate.

The median paired savings at 100 Mbit/s were **88.28 ms** and **82.40 ms**. Pair requests within rounds before taking medians. Subtracting the two bar lengths gives a different statistic.

[Android trials](study/mobile/raw) · [Inference agreement](study/mobile/summary/agreement.csv) · [Intel NPU trials](study/edge/records/physical.csv) · [Protocol and limitations](docs/replication.md#physical-receivers)

## Find the implementation

| Paper | Start here | What to check |
| :--- | :--- | :--- |
| Fig. 1, Algorithms 1 and 2 | [Reference solver](delivery/core.py) | Worst path, feasibility, prefix and allocation |
| Tables I to IV | [Profile replay](delivery/benchmarks.py) · [Original solver](study/solver.py) | Frozen fit, check regret and path witness |
| Table V | [Socket receiver](study/physical.py) · [ARM receiver](study/mobile/phone.cpp) | Time to first prediction |
| Tables VI and VII | [Replay](study/traces.py) · [Allocation](study/cache.py) · [Geographic transfer](study/replication/external_replay.py) | Deadline outcomes and storage budgets |
| Device supplement | [Android](study/mobile) · [Intel NPU](study/edge) · [GPU](study/replication/energy.py) | Hardware timings with different measurement boundaries |
| Tests | [Independent enumeration](tests/test_delivery.py) · [Offline audit](tools/offline_audit.py) | Tiny instances and archived evidence |

See [sources and reuse](docs/sources.md) for the quantization code, data providers, software and scope. Model weights, raw network traces, handset binaries and dataset images are acquired separately.
