# DMCA-CBM: Dynamic Multi-round Concept Activation for Concept Bottleneck Models

This repository contains the public implementation of **Dynamic Multi-round Concept Activation (DMCA)** for concept bottleneck models.

## Abstract

Concept Bottleneck Models ground predictions in human-interpretable concepts, but existing VLM-based CBMs usually rely on static one-shot activation. DMCA introduces an iterative "Ask-Respond-Update" process that queries hierarchical visual evidence and refines concept representations with semantic anchoring. Experiments on natural and medical benchmarks show improvements in classification performance and visual faithfulness.

Code is available at https://github.com/lishijun0411/DMCA-CBM.

<p align="center">
  <img src="./assets/intro.png" alt="DMCA overview" width="100%">
</p>

*Figure 1. Comparison between the traditional static concept activation paradigm and our proposed Dynamic Multi-round Concept Activation (DMCA) framework. Sub-figure (a) illustrates the static one-shot mechanism used in existing VLM-based CBMs, which directly projects global visual features to concept scores while ignoring hierarchical feature details. Sub-figure (b) presents our dynamic multi-round mechanism that mimics the human cognitive inquiry process through an iterative "Ask-Respond-Update" loop, actively seeking concept-specific visual evidence and fusing them to adaptively refine visual representations for precise concept activation.*

## Repository Structure

```text
DMCA-CBM-open/
  train.py              # training, validation, and checkpoint selection
  evaluate.py           # checkpoint evaluation
  data.py               # generic loader for prepared ImageFolder splits
  concepts.py           # concept-bank loading and validation
  utils.py              # scheduler, metrics, and seed setup
  model/
    dmca.py              # DMCA-CBM main model
    simple_cbm.py        # static CBM baseline
```

The model modules and training flow retain the structure of our research code. The epoch loop, losses, optimizer groups, validation, and checkpoint selection are written directly in `train.py`.

## Environment

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

The experimental environment follows [MVP-CBM](https://github.com/wcj6/MVP-CBM). The public model entry uses DINOv2 ViT-L/14 with the OpenAI CLIP ViT-L/14 text encoder. Natural-image datasets follow the source and preparation convention used by [LaBo](https://github.com/YueYANG1996/LaBo), while medical-image datasets follow MVP-CBM.

## Data and Concepts

Dataset preprocessing scripts, generated concept banks, class-concept matrices, checkpoints, experimental logs, and private evaluation utilities are not included.

Users must independently prepare:

1. ImageFolder-style `train`, `val`, and `test` splits.
2. A concept-bank JSON file.
3. A class-concept matrix with shape `[num_classes, num_concepts]` when concept supervision is enabled.

The required formats are summarized in [`docs/DATA.md`](docs/DATA.md).

## Training

```bash
python train.py \
  --data-root /path/to/prepared_dataset \
  --concept-file /path/to/concepts.json \
  --class-concept-file /path/to/class_concept.npy \
  --num-classes 200 \
  --output-dir outputs/dmca_run \
  --device cuda:0
```

The classification, concept-supervision, and consistency losses are combined directly in `train.py`. To run without the class-level concept supervision term, add `--disable-concept-loss`.

For the static CBM baseline, add:

```bash
--model simple_cbm
```

## Evaluation

```bash
python evaluate.py \
  --data-root /path/to/prepared_dataset \
  --concept-file /path/to/concepts.json \
  --num-classes 200 \
  --checkpoint outputs/dmca_run/best.pth \
  --split test \
  --device cuda:0
```

## Citation

The BibTeX entry will be added after publication.

## Acknowledgements

This implementation uses PyTorch, timm, OpenAI CLIP, torchvision, and scikit-learn. We acknowledge MVP-CBM for the environment and medical-data preparation reference, and LaBo for the natural-image data preparation reference.
