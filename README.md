# OPAL: Structural Domain Adaptation via Operator Alignment

Official implementation of **"Structural Domain Adaptation via Operator Alignment"**, published at
**WSDM 2027** (the 20th ACM International Conference on Web Search and Data Mining, Hong Kong).

[Paper (DOI)](https://doi.org/10.1145/3862322.3863658) ·
[Supplementary material](supplementary.pdf)

Biniyam Aschalew Tolera, Akotet Yeshaw Tesema, Cheonwoo Lee, Dooho Lee, Aikta Arya, Jaemin Yoo

---

## Overview

Unsupervised graph domain adaptation (UGDA) transfers a node classifier from a labeled source graph
to an unlabeled target graph. Besides shifts in node attributes, the two graphs differ in
**structure**, so even identically distributed features can be transformed differently by message
passing on each graph. Aligning representations alone does not control this structural component.

OPAL learns a separate graph filter for each domain and aligns their **propagation behavior**
directly:

1. **Realized filters.** Each domain applies a learnable polynomial filter
   $R_d = \sum_{k=0}^{K} a_{d,k} S_d^k$ to shared hidden features, where $S_d$ is the normalized
   adjacency of graph $d$.
2. **Class-conditional probes.** For each class, source labels and target predictions define a
   pooled feature distribution. Both filters are applied to independent, domain-sized probes drawn
   from this shared distribution, so differences in their responses reflect the graphs and filters
   rather than the input features.
3. **Operator and residual losses.** The *operator loss* compares the source and target responses to
   the probes. The *residual loss* measures, within each domain, how closely the probe responses
   match the responses to the observed graph data. The paper shows that the gap between the
   probe-based discrepancy and the true post-propagation discrepancy is at most twice this residual.

Because responses are compared as distributions over feature space, OPAL handles graphs of
different sizes and requires no node correspondence or eigendecomposition.

<p align="center">
  <img src="assets/method-overview.png" width="85%" alt="Overview of OPAL">
</p>

**Results.** Across 16 directed transfers on four UGDA benchmarks (Airport, Blog, Citation,
Twitch), OPAL achieves the highest average target Micro-F1 (68.07), the best average rank (1.88),
and the highest score on 13 tasks among 15 baselines. See the paper for the full results.

## Repository structure

```text
OPAL/
├── run.py                  # command-line entry point: train / infer
├── opal/
│   ├── model.py            # OPAL objective: operator, residual, feature, entropy losses
│   ├── network.py          # two-domain network with domain-specific realized filters
│   ├── filters.py          # learnable monomial graph filter
│   ├── mmd.py              # sampled multi-bandwidth RBF-MMD
│   ├── data.py             # Citation data loader
│   └── utils.py            # seeding, target validation/test split, F1 metrics
├── dataset/README.md       # how to obtain and arrange the data
├── supplementary.pdf       # supplementary material (proofs, protocol, search spaces)
└── requirements.txt
```

## Installation

Python 3.10 or newer is required. Install PyTorch for your platform first
([instructions](https://pytorch.org/get-started/locally/)), then the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data

The code uses the Citation benchmark (ACMv9, Citationv1, DBLPv7) distributed by
[PyGDA](https://github.com/pygda-team/pygda). Follow [`dataset/README.md`](dataset/README.md) to
download the files and place them under `dataset/<domain>/raw/`.

## Usage

Train on Citationv1 → ACMv9 with the default hyperparameters:

```bash
python run.py train --data-root dataset --checkpoint opal.pt --device cuda:0 --seed 2026
```

Training never reads target labels. After the final epoch, the script prints source and target
Micro-/Macro-F1 on a fixed 20% / 80% target validation/test split (the paper reports test
Micro-F1) and saves a checkpoint.

Predict target classes with a trained checkpoint:

```bash
python run.py infer --data-root dataset --checkpoint opal.pt --output predictions.pt --device cuda:0
```

`predictions.pt` contains the target logits, predicted classes, and node indices. Use
`--device cpu` if CUDA is unavailable.

Other Citation transfers can be selected with `--source` and `--target`
(`ACMv9`, `Citationv1`, `DBLPv7`). The defaults were tuned for Citationv1 → ACMv9, so other pairs
may need different settings.

### Hyperparameters

Every hyperparameter is a command-line flag (`python run.py train --help`). The main ones are:

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 400 | training epochs |
| `--lr`, `--weight-decay` | 5e-4, 1e-2 | Adam optimizer |
| `--max-order` | 15 | maximum propagation order $K$ of each filter |
| `--lambda-opal` | 0.05 | weight of the operator-alignment loss ($L_{op} + L_{res}$) |
| `--lambda-feature` | 0.25 | weight of the pre-propagation feature MMD |
| `--lambda-entropy` | 0.01 | weight of the target entropy |
| `--response-budget` | 256 | response rows $B$ per MMD estimate |
| `--estimate-budget` | 6 | class-conditional MMD estimates $M$ per step |
| `--max-repetitions` | 5 | maximum repetitions $r_{\max}$ per class |

## Implementation notes

* The training discrepancy is the squared MMD with a sum of five RBF kernels whose bandwidths are
  $2^{-2},\dots,2^{2}$ times the mean pairwise squared distance of the pooled samples.
* Hidden features and target class weights are detached inside the operator and residual losses,
  so these losses update only the two realized filters.
* Each class-conditional term averages $r = \max(1, \min(r_{\max}, \lfloor M / C \rfloor))$
  estimates, where $C$ is the number of classes. For the five-class Citation data, $r = 1$.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{tolera2027opal,
  title     = {Structural Domain Adaptation via Operator Alignment},
  author    = {Tolera, Biniyam Aschalew and Tesema, Akotet Yeshaw and Lee, Cheonwoo and
               Lee, Dooho and Arya, Aikta and Yoo, Jaemin},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and
               Data Mining (WSDM '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3862322.3863658}
}
```

## Acknowledgments

Data loading follows the [PyGDA](https://github.com/pygda-team/pygda) benchmark, and the Citation
datasets originate from the [ASN paper](https://arxiv.org/abs/2103.13355).
