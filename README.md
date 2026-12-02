# OPAL: Structural Domain Adaptation via Operator Alignment

Official implementation for **WSDM 2027**.

[Paper (DOI)](https://doi.org/10.1145/3862322.3863658) ·
[Supplementary material](supplementary.pdf)

Biniyam Aschalew Tolera, Akotet Yeshaw Tesema, Cheonwoo Lee, Dooho Lee, Aikta Arya, Jaemin Yoo

## Overview

OPAL transfers a node classifier from a labeled source graph to an unlabeled target graph. It learns
a polynomial filter for each graph and aligns their responses to probes drawn from a shared
class-conditional feature distribution. A residual loss compares the probe and graph-data responses
within each domain.

<p align="center">
  <img src="assets/method-overview.png" width="85%" alt="Overview of OPAL">
</p>

Across 16 transfers on Airport, Blog, Citation, and Twitch, OPAL leads on 13 tasks and achieves
the highest average target Micro-F1 (68.07) compared with 15 baselines.

## Setup

Use Python 3.10 or newer. [Install PyTorch](https://pytorch.org/get-started/locally/) for your
platform, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

Follow the [dataset instructions](dataset/README.md) to set up the Citation data distributed by PyGDA.

## Usage

Train on Citationv1 → ACMv9, then run inference on the target graph.

```bash
python run.py train
python run.py infer
```

Training uses source labels and saves `opal.pt`. After the final epoch, it reports Micro-F1 and
Macro-F1 on the source graph and the target validation and test splits (20% and 80%). Inference
saves target logits, predicted classes, and node indices to `predictions.pt`.

Use `--device cpu` on either command to run on CPU. Pass `--source` and `--target` to `train` to
select another transfer among ACMv9, Citationv1, and DBLPv7.

## Citation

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
