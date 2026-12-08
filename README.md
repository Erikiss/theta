<div align="center">
<h1>Theta</h1>

**A foundation model of neural networks**

Encode model weights into a compact, differentiable latent space—and decode them back into functional networks.

[Blog](https://weightspacelabs.ai/theta/?utm_source=github&utm_medium=readme&utm_campaign=theta-release) · [Models](https://huggingface.co/collections/weightspacelabs/theta) · [Quickstart](notebooks/quickstart.ipynb)

[![PyPI](https://img.shields.io/badge/PyPI-wsl--theta-blue)](https://pypi.org/project/wsl-theta/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://pypi.org/project/wsl-theta/)
[![Tests](https://github.com/weightspacelabs/theta/actions/workflows/tests.yml/badge.svg)](https://github.com/weightspacelabs/theta/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[![Theta 200M on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Theta%20200M-yellow)](https://huggingface.co/weightspacelabs/theta-200M)
[![Theta 1B on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Theta%201B-yellow)](https://huggingface.co/weightspacelabs/theta-1B)
[![Theta 3B on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Theta%203B-yellow)](https://huggingface.co/weightspacelabs/theta-3B)

</div>

---

![Theta's architecture and the two signals that condition it](docs/assets/fig3_architecture.png)

*A conditional VAE architecture of Theta. See [blog](https://weightspacelabs.ai/theta/?utm_source=github&utm_medium=readme&utm_campaign=theta-release) for details.*

---

## Why weight space?

Today's neural networks learn from text, images, or code. 
**Theta** learns from the networks themselves by encoding and decoding model weights directly. 
Its largest checkpoint is a [3B-parameter transformer](https://huggingface.co/weightspacelabs/theta-3B) 
trained on **50,000 open-weight models**, curated from more than 3.2 million models on [Hugging Face](https://huggingface.co/). 
It compresses models into a compact latent space where they can be compared, refined, and optimized. 
Despite being trained only to reconstruct weights (not functions of weights), 
Theta already shows useful capabilities: related models fall together in the latent space; an ImageNet ResNet-50 reaches **60.4% top-1 accuracy** after reconstruction and **67.4%** after 10 refinement steps (original: 76.3%); and a small CIFAR-10 CNN reaches 66% test accuracy in **2.8× fewer steps** than Adam on its weights.

![What Theta can do today](docs/assets/tldr_panels_0.5x.gif)

*What Theta can do today. 
The diagram on the right shows CIFAR-10 test accuracy curves for one representative seed. 
Vertical markers show when each run crosses 66%. 
The 2.8× result is the median over 10 seeds; 
See the [blog post's experiment details](https://weightspacelabs.ai/theta/?utm_source=github&utm_medium=readme&utm_campaign=theta-release#res-lopt).*

## Results

| Model | Reconstruction, top-1 ↑ | After 10 refinement steps, top-1 ↑ | Latent optimization, speedup over Adam ↑ |
|---|---:|---:|---:|
| [![Theta 200M on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-theta--200M-yellow)](https://huggingface.co/weightspacelabs/theta-200M) | 37.9% | 44.6% | 1.33× |
| [![Theta 1B on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-theta--1B-yellow)](https://huggingface.co/weightspacelabs/theta-1B) | 47.7% | 55.1% | 1.23× |
| [![Theta 3B on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-theta--3B-yellow)](https://huggingface.co/weightspacelabs/theta-3B) | **55.0%** | **65.3%** | **1.46×** |

Reconstruction: average top-1 accuracy of 6 networks decoded from Theta's latents (originals: 77.7%), before and after 10 latent refinement steps. Latent optimization: fewer steps to the same test accuracy than Adam on the weights, geometric mean over a CIFAR-10 CNN, a tiny ViT, and a Higgs MLP. 
Details in the [blog post](https://weightspacelabs.ai/theta/?utm_source=github&utm_medium=readme&utm_campaign=theta-release).

<details>
<summary>Per network: reconstruction and refinement</summary>

Top-1 accuracy from the encoder latents → after 10 refinement steps ("unseen": from our model zoos, not in Theta's training collection).

| Network | Original | Theta-200M | Theta-1B | Theta-3B |
|---|---:|---:|---:|---:|
| ResNet-18, CIFAR-10 (unseen) | 86.3% | 79.0 → 80.6% | 82.0 → 82.7% | 83.0 → 84.4% |
| ResNet-18, CIFAR-100 (unseen) | 69.6% | 59.1 → 63.2% | 58.2 → 65.9% | 60.3 → 65.4% |
| ViT-S, CIFAR-10 (unseen) | 85.1% | 39.2 → 60.9% | 64.1 → 74.7% | 73.3 → 81.8% |
| ResNet-18, ImageNet | 69.7% | 34.0 → 42.6% | 45.8 → 54.1% | 52.3 → 62.4% |
| ResNet-50, ImageNet | 76.3% | 16.2 → 19.9% | 35.8 → 52.7% | 60.4 → 67.4% |
| ViT-S, ImageNet | 79.4% | 0.1 → 0.1% | 0.3 → 0.6% | 0.8 → 30.6% |
| **Average** | **77.7%** | **37.9 → 44.6%** | **47.7 → 55.1%** | **55.0 → 65.3%** |
| GPT-2 (6 layers × 128), LM1B: next-token loss ↓ | 4.75 | 7.69 → 6.28 | 7.55 → 6.21 | 6.49 → 5.75 |

</details>

<details>
<summary>Per task: latent optimization</summary>

Steps to reach the same test accuracy (median of 10 seeds) and the speedup over Adam on the weights. Plain latent optimization, without the shell constraint.

| Task | Adam | Theta-200M | Theta-1B | Theta-3B |
|---|---:|---:|---:|---:|
| CIFAR-10 CNN (66% test accuracy) | 7,934 | 3,534 (2.25×) | 5,037 (1.58×) | 3,766 (2.11×) |
| Tiny ViT, CIFAR-10 | 3,060 | 2,860 (1.07×) | 3,150 (0.97×) | 2,540 (1.20×) |
| Higgs MLP | 1,730 | 1,780 (0.97×) | 1,430 (1.21×) | 1,400 (1.24×) |
| **Geometric mean** | | **1.33×** | **1.23×** | **1.46×** |

On the CNN, Adam is at the published learning rate of the NiNo setup; on the other tasks, Adam is tuned. With the shell constraint, Theta-200M trains the CNN in 2,822 steps (2.81×).

</details>

## Installation

```bash
pip install wsl-theta
```

## Quickstart Guide

### Encode and decode

Use Theta to obtain an embedding for a PyTorch model and decode it back into a PyTorch model.

Example roundtrip using a ViT (see [the full example](notebooks/quickstart.ipynb)):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weightspacelabs/theta/blob/main/notebooks/quickstart.ipynb)

```python
from theta import WeightSpacePipeline
from torchvision.models import VisionTransformer


def make_model() -> VisionTransformer:
    return VisionTransformer(
        image_size=32,
        patch_size=4,
        num_layers=12,
        num_heads=6,
        hidden_dim=384,
        mlp_dim=1536,
        num_classes=10,
    ).eval()


pipeline = WeightSpacePipeline.from_pretrained(
    "weightspacelabs/theta-200M"
).to("cuda")

input_model = make_model()
encoded = pipeline.encode(input_model)
decoded = pipeline.decode(encoded)
state_dict = decoded.state_dict

reconstructed_model = make_model()
reconstructed_model.load_state_dict(state_dict)
```

### LAPE and description conditioning

LAPE provides layer-level context for custom architectures and a description guides the decoder toward the model's intended task and behavior. If omitted, the checkpoint's learned null description is used.

Each signal must be a finite 1D tensor with at least 512 values. Theta normalizes the first 512, so full 4096-dimensional `Qwen/Qwen3-Embedding-8B` outputs can be passed directly.

```python
encoded = pipeline.encode(input_model, lape=lape)
decoded = pipeline.decode(encoded, lape=lape, description=description)
```

For custom architectures, `lape` maps every floating-point, non-empty state-dict key to a vector generated from its exact key and shape with Theta's LAPE prompt. Reuse the dictionary for encoding and decoding. The [quickstart](notebooks/quickstart.ipynb) demonstrates text descriptions and custom LAPE through Hugging Face inference (`HF_TOKEN` required).

LAPE embeddings are resolved in priority order:

- An explicit `lape=` dictionary.
- The checkpoint's bundled store, searched by exact tensor name and shape.

### Save and load a pipeline locally

```python
pipeline.save_pretrained("theta-pipeline")
pipeline = WeightSpacePipeline.from_pretrained("theta-pipeline").to("cuda")
```

Local loading reads the model and bundled LAPE store directly from the saved directory without contacting the Hub.

### Load the core model with Transformers

```python
from theta import ThetaModel

model = ThetaModel.from_pretrained("weightspacelabs/theta-3B")
```

`ThetaModel` selects the checkpoint's `model` subfolder automatically. For a standalone model directory, pass `subfolder=""`.

## Experiment demos

The [`notebooks/`](notebooks/) directory contains runnable experiments from the [blog](https://weightspacelabs.ai/theta/?utm_source=github&utm_medium=readme&utm_campaign=theta-release):

- [Embed.ipynb](notebooks/embed.ipynb) for `5.1 Embedding models`, including [50k model embeddings](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weightspacelabs/theta/blob/main/notebooks/embed.ipynb)
- [Refine.ipynb](notebooks/refine.ipynb) for `5.2 Reconstruction` and `5.3 Latent refinement` · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weightspacelabs/theta/blob/main/notebooks/refine.ipynb)
- [Train.ipynb](notebooks/train.ipynb) for `5.4 Latent optimization` · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weightspacelabs/theta/blob/main/notebooks/train.ipynb)


## Evaluation model zoss

We release our evaluation model zoos on [Hugging Face](https://huggingface.co/collections/weightspacelabs/eval-model-zoos), 
so that every result can be reproduced.


## Related work

[![SANE — Schürholt et al.](https://img.shields.io/badge/SANE-Sch%C3%BCrholt%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2406.09997)
[![HuggingSANE — Falk et al.](https://img.shields.io/badge/HuggingSANE-Falk%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2510.02096)
[![GeoSANE — Hanna et al.](https://img.shields.io/badge/GeoSANE-Hanna%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2603.23408)
[![WeightCLIP — Asefaw et al.](https://img.shields.io/badge/WeightCLIP-Asefaw%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2607.03551)
[![NiNo — Knyazev et al.](https://img.shields.io/badge/NiNo-Knyazev%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2409.04434)
[![GHN-3 — Knyazev et al.](https://img.shields.io/badge/GHN--3-Knyazev%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2303.04143)
[![Weight Space Learning needs to unify benchmarking!](https://img.shields.io/badge/WSL%20Benchmarking-NeurIPS-blue.svg)](https://openreview.net/forum?id=r2QmG8OjJ9)
[![A Survey of Weight Space Learning — Han et al.](https://img.shields.io/badge/WSL%20Survey-Han%20et%20al.-b31b1b.svg)](https://arxiv.org/abs/2603.10090)
[![Awesome Weight Space Learning](https://img.shields.io/badge/Awesome%20WSL-GitHub-blue.svg)](https://github.com/Zehong-Wang/Awesome-Weight-Space-Learning)

## Citation

```bibtex
@article{wsl2026theta,
  author = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year = {2026},
  note = {https://weightspacelabs.ai/theta/}
}
```

## Contributing
Pull requests and github issues are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License

Code is released under the [MIT License](LICENSE). Check the individual model cards for checkpoint-specific terms and notices.
