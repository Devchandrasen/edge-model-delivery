[Overview](../README.md) · [Algorithms](method.md) · [Sources](sources.md)

# Replicating the results

Use the tag [v1.0.0](https://github.com/Devchandrasen/edge-model-delivery/tree/v1.0.0) for the paper. Choose the smallest run that answers your question.

| Question | Inputs | Command from the repository root |
| :--- | :--- | :--- |
| How does Fig. 1 work? | Python 3.10+ | `python -m delivery demo` |
| Do the plans follow from the timing records? | Included profiles | `python -m delivery replay --all` |
| Do the headline numbers follow from the records? | Included CSV files | `python -m delivery verify` |
| Does optimization agree with enumeration? | Generated small cases | `python -m unittest discover -s tests -v` |
| Can I rerun the original data checks? | Python 3.12, NumPy and pandas | `python tools/offline_audit.py` |
| Will a new receiver behave the same way? | Models, datasets and hardware | [New measurements](#new-measurements) |

## Offline checks

The first four commands need only the standard library. The profile replay computes per-block medians on each half of the recorded rounds. It chooses a format sequence on the first half, holds it fixed and measures regret on the second. It also checks an adverse path. The twelve profiles span two catalogs and two block sizes.

The verification command aggregates saved measurements. In particular, 5,395,521 starts come from 11 US driving logs with overlapping windows. The records summarize those starts. Rebuilding the replay from individual throughput samples requires downloading the logs. Interpret variation across logs with care.

To rerun the original analyses in a temporary directory, install the two analysis packages in a Python 3.12 environment.

```sh
python -m pip install numpy==2.3.5 pandas==2.3.3
python tools/offline_audit.py
```

The script copies the included records to a scratch directory before running [the main audit](../study/audit.py), [replication checks](../study/replication/check.py), [NPU checks](../study/edge/check_device.py) and [Android analysis](../study/mobile/analyze.py). It never connects to a phone. Run `python tools/figures.py` to rebuild the README graphics.

## New measurements

Use a separate checkout for new runs. The research scripts write to their local results folders and replace tables. Keep the released copy for comparison. The recorded setup used Windows, Python 3.12 and CUDA for model preparation. Use a matching CUDA build of PyTorch for the hardware experiments. Timing results depend on the host, thread scheduling and thermal state.

### Smaller catalog

From the repository root, run the following in order. The first download includes the CIFAR datasets, checkpoints and European traces. See [input sources](sources.md) for provenance.

```sh
cd study
python -m pip install -r requirements.txt -r replication/requirements-extra.txt
python fetch.py
python select_model.py upstream inputs/c10.pt inputs
python prepare.py
python external.py
python profile_blocks.py
python solver.py
python separation.py
python traces.py
python physical.py
python cache.py
python placement_controls.py
python cache_socket.py
python audit.py
```

The select step recreates the development search. Model selection precedes test evaluation. For trace analysis with the released profiles, use `python fetch.py --traces-only` and start at `python traces.py`, skipping the socket measurements that need model files.

### Larger catalog and US evaluation

Starting in `study/`, generate the weights and decoder profiles before the external replay. The solver uses the current working directory. The replay downloads the US trace archive and fits allocation on the European logs.

```sh
cd replication
python datasets.py
python large.py
python profiles.py
python ../solver.py
python external_replay.py
python external_ceiling.py
python scale.py
```

For trace replay alone, retain both released sets of profiles and plans, fetch the European traces from `study/`, then run the two external scripts in `study/replication/`. The optional [energy experiment](../study/replication/energy.py) needs a compatible NVIDIA GPU with NVML.

## Physical receivers

### Samsung SM-S928B

The Android experiment uses a single CPU thread for inference with a resident ONNX graph. A paced local socket supplies bytes. The timing interval covers transfer, decoding, restoration and first prediction. It excludes graph creation, fixture staging and radio service. Each pair compares policies on the same model, rate and round. The 100 Mbit/s median savings of 88.28 and 82.40 ms use these pairs.

Use the frozen plans, chosen model files and prediction records from the release. Prepare the CIFAR inputs and the three larger checkpoints as above. The host used ONNX 1.21.0, ONNX Runtime 1.26.0, Android platform tools and NDK 28.2.13676358. The Android runtime is 1.22.0. Set `ANDROID_NDK_HOME` to the NDK installation directory. The last two device commands require one authorized USB Android handset. They copy the test executable and generated fixtures to a temporary device directory, run the benchmark and remove those files. Only use fixtures generated by these scripts.

Run these PowerShell commands starting in `study/`.

```powershell
python -m pip install onnx==1.21.0 onnxruntime==1.26.0
$env:STUDY_ROOT = (Get-Location).Path
$env:TBD_REPLICATION = Join-Path $env:STUDY_ROOT 'replication'
Set-Location replication
./build_arm.ps1
python export_mobile.py R50 CN ViT
Set-Location ../mobile
python deps.py
./build.ps1
python pack.py
python examples.py
python device.py decode
python device.py infer
python analyze.py
```

Compare [individual trials](../study/mobile/raw) with [summary tables](../study/mobile/summary). The larger models have decoder measurements only. Their timings exclude inference. The separate prediction panel checks 500 images per CIFAR task.

### Intel NPU

This experiment includes graph creation and compilation on each request. Its latency is not directly comparable with the resident Android graph. The hardware run used Intel AI Boost with OpenVINO 2026.5.1. The scripts require the NPU to be available. The original preprocessing used CUDA outside the timed path.

From `study/` with the smaller catalog prepared, run

```sh
python edge/npu_base.py
python edge/trial.py
python edge/accuracy.py
python edge/disagreements.py
python edge/compare_backend.py
python edge/summarize.py
```

See the [trial records](../study/edge/records/physical.csv) for the execution device and per-stage timers. The offline checks target the released measurements. New hardware timings will generally differ.
