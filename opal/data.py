"""Loader for the Citation domains distributed by PyGDA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

CITATION_DOMAINS = ("ACMv9", "Citationv1", "DBLPv7")


def load_citation_domain(data_root: str | Path, domain: str) -> Data:
    """Load `<data_root>/<domain>/raw/<domain>_{docs,edgelist,labels}.txt`.

    Returns a PyG `Data` object with node features `x`, edges `edge_index`,
    labels `y`, and the original node order in `node_indices`.
    """
    if domain not in CITATION_DOMAINS:
        raise ValueError(f"unknown Citation domain {domain!r}; expected one of {CITATION_DOMAINS}")
    raw = Path(data_root) / domain / "raw"
    paths = {
        "features": raw / f"{domain}_docs.txt",
        "edges": raw / f"{domain}_edgelist.txt",
        "labels": raw / f"{domain}_labels.txt",
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing Citation files (see dataset/README.md): " + ", ".join(missing)
        )

    x = torch.from_numpy(np.loadtxt(paths["features"], delimiter=",", dtype=np.float32))
    edge_index = (
        torch.from_numpy(np.loadtxt(paths["edges"], delimiter=",", dtype=np.int64))
        .t()
        .contiguous()
    )
    y = torch.from_numpy(np.loadtxt(paths["labels"], dtype=np.int64)).reshape(-1)

    if x.ndim != 2 or edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"unexpected array shapes in {domain}")
    if x.size(0) != y.numel():
        raise ValueError(f"feature and label counts differ in {domain}")
    if edge_index.numel() and int(edge_index.max()) >= y.numel():
        raise ValueError(f"edge index exceeds the node count in {domain}")

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=y.numel(),
        node_indices=torch.arange(y.numel(), dtype=torch.long),
    )
