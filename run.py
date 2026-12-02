"""Train OPAL on a Citation transfer and run target-domain inference.

Examples:
    python run.py train --data-root dataset --checkpoint opal.pt --device cuda:0 --seed 2026
    python run.py infer --data-root dataset --checkpoint opal.pt --output predictions.pt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch

from opal import OPAL, OPALConfig
from opal.data import CITATION_DOMAINS, load_citation_domain
from opal.utils import classification_metrics, set_seed, target_validation_split

CHECKPOINT_KEYS = {"state_dict", "input_dim", "num_classes", "config", "domains", "seed"}


def get_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; use --device cpu")
    return device


def train(
    data_root: str | Path,
    checkpoint: str | Path,
    source_domain: str = "Citationv1",
    target_domain: str = "ACMv9",
    device_name: str = "cuda:0",
    seed: int = 2026,
    epochs: int = 400,
    learning_rate: float = 5e-4,
    weight_decay: float = 1e-2,
    config: OPALConfig | None = None,
) -> dict[str, float]:
    """Train for a fixed number of epochs and report final-epoch metrics."""
    config = config or OPALConfig()
    device = get_device(device_name)
    source = load_citation_domain(data_root, source_domain).to(device)
    target = load_citation_domain(data_root, target_domain).to(device)
    if source.x.size(1) != target.x.size(1):
        raise ValueError("source and target feature dimensions differ")
    input_dim = int(source.x.size(1))
    num_classes = int(source.y.max().item()) + 1

    set_seed(seed)
    model = OPAL(input_dim, num_classes, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        loss, _ = model.objective(source, target)  # target labels are never used here
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        source_logits = model(source, source=True)
        target_logits = model(target, source=False)
    validation, test = target_validation_split(target.y)
    metrics = {}
    for prefix, logits, labels in (
        ("source", source_logits, source.y),
        ("target_validation", target_logits[validation], target.y[validation]),
        ("target_test", target_logits[test], target.y[test]),
    ):
        for name, value in classification_metrics(logits, labels).items():
            metrics[f"{prefix}_{name}"] = value

    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "input_dim": input_dim,
            "num_classes": num_classes,
            "config": config.to_dict(),
            "domains": {"source": source_domain, "target": target_domain},
            "seed": seed,
            "training": {"epochs": epochs, "learning_rate": learning_rate,
                         "weight_decay": weight_decay},
        },
        checkpoint,
    )
    print(json.dumps(metrics, sort_keys=True))
    return metrics


def infer(
    data_root: str | Path,
    checkpoint: str | Path,
    output: str | Path,
    device_name: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Predict target-domain classes with a trained checkpoint (no labels are used)."""
    device = get_device(device_name)
    try:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 1.13
        saved = torch.load(checkpoint, map_location=device)
    if not CHECKPOINT_KEYS.issubset(saved):
        raise ValueError(f"{checkpoint} is not an OPAL checkpoint")

    target = load_citation_domain(data_root, saved["domains"]["target"]).to(device)
    if target.x.size(1) != saved["input_dim"]:
        raise ValueError("target feature dimension does not match the checkpoint")
    model = OPAL(saved["input_dim"], saved["num_classes"], OPALConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        logits = model(target, source=False).cpu()

    predictions = {
        "logits": logits,
        "predicted_classes": logits.argmax(dim=1),
        "node_indices": target.node_indices.cpu(),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(predictions, output)
    print(json.dumps({"num_predictions": int(logits.size(0)), "output": str(output)}))
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train OPAL and save a checkpoint")
    train_parser.add_argument("--data-root", default="dataset")
    train_parser.add_argument("--checkpoint", default="opal.pt")
    train_parser.add_argument("--source", default="Citationv1", choices=CITATION_DOMAINS)
    train_parser.add_argument("--target", default="ACMv9", choices=CITATION_DOMAINS)
    train_parser.add_argument("--device", default="cuda:0")
    train_parser.add_argument("--seed", type=int, default=2026)
    train_parser.add_argument("--epochs", type=int, default=400)
    train_parser.add_argument("--lr", type=float, default=5e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-2)
    for field in fields(OPALConfig):  # every model hyperparameter is a flag
        train_parser.add_argument(
            f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default
        )

    infer_parser = commands.add_parser("infer", help="predict target classes from a checkpoint")
    infer_parser.add_argument("--data-root", default="dataset")
    infer_parser.add_argument("--checkpoint", default="opal.pt")
    infer_parser.add_argument("--output", default="predictions.pt")
    infer_parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "train":
        config = OPALConfig(**{f.name: getattr(args, f.name) for f in fields(OPALConfig)})
        train(
            args.data_root, args.checkpoint, args.source, args.target, args.device,
            args.seed, args.epochs, args.lr, args.weight_decay, config,
        )
    else:
        infer(args.data_root, args.checkpoint, args.output, args.device)


if __name__ == "__main__":
    main()
