[Overview](../README.md) · [Algorithms](method.md) · [Replication](replication.md)

# Sources and reuse

## Research implementation

The [reference package](../delivery/) implements the ordered decoder, minimax plan selection, deadline audit and cache allocation. The [study directory](../study/) contains the experimental implementation and measurement records. Cite the paper titled *When Can Compression Save a Deadline? Regret and Caching in Edge Model Delivery* and identify the [v1.0.0 snapshot](https://github.com/Devchandrasen/edge-model-delivery/tree/v1.0.0) when comparing results. This is a research manuscript. A journal publication identifier has not been assigned here.

The quantizer follows the [underlying work on evolutionary compression](https://doi.org/10.1109/TBDATA.2026.3744883). Two Python modules under [study/upstream](../study/upstream/) come from [EvoDeepQuantization at the pinned revision](https://github.com/rkhosrowshahi/EvoDeepQuantization/tree/aaae32c122b399c2724b655aa74aadae3e96135c). The [original MIT notice](../study/upstream/LICENSE) covers that upstream code. The import checks require the original file hashes.

## Data and models

| Material | Provider | Acquisition record |
| :--- | :--- | :--- |
| CIFAR images and labels | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) | [Fetch script](../study/fetch.py) |
| ResNet checkpoints | [MOEA compression models](https://huggingface.co/Raasa/moea-compression-checkpoints) | [Revision and digests](../study/fetch.py) |
| VGG and MobileNet | [PyTorch CIFAR models](https://github.com/chenyaofo/pytorch-cifar-models) | [Model manifest](../study/external_sources.csv) |
| Larger models and validation images | [Torchvision](https://github.com/pytorch/vision) and [Imagenette](https://github.com/fastai/imagenette) | [Download script](../study/replication/datasets.py) and [SHA256 list](../study/replication/model_inputs.sha256) |
| Belgian and Irish traces | [Ghent](https://users.ugent.be/~jvdrhoof/dataset/) and [UCC MISL](https://github.com/uccmisl/5Gdataset) | [Fetch script](../study/fetch.py) |
| US static and driving logs | [iCellSpeed](https://github.com/mssn/iCellSpeed-Dataset) | [Pinned revision and session filters](../study/replication/external_replay.py) |

Check each provider's terms before downloading or redistributing inputs. This repository includes derived performance records, decisions and prediction arrays. The external downloads supply model weights, image data and raw network logs. The [Android dependency script](../study/mobile/deps.py) obtains native libraries separately.

No project-wide license is specified. The upstream notice applies to its respective files. Codex assisted with implementation, documentation and consistency checks. The automated checks do not constitute independent peer review.
