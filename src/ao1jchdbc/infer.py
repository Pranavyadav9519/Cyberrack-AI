"""Inference script for the ao1jchdbc example model."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .model import build_model


def load_checkpoint(path: str):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt


def predict(checkpoint_path: str, vector: np.ndarray = None):
    ckpt = load_checkpoint(checkpoint_path)
    input_dim = ckpt.get("input_dim")
    num_classes = ckpt.get("num_classes")
    hidden = ckpt.get("hidden", 64)

    model = build_model(input_dim=input_dim, num_classes=num_classes, hidden=hidden)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if vector is None:
        vector = np.random.randn(input_dim).astype(np.float32)

    x = torch.from_numpy(vector.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        pred = int(np.argmax(probs))

    return {"pred": pred, "probs": probs.tolist()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument(
        "--vector",
        type=str,
        default=None,
        help="Optional JSON array (e.g. '[0.1, 0.2, ...]') to use as input features.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(2)

    vector = None
    if args.vector:
        try:
            arr = json.loads(args.vector)
            vector = np.array(arr, dtype=np.float32)
        except Exception as e:
            print(f"Failed to parse --vector: {e}", file=sys.stderr)
            sys.exit(2)

    out = predict(str(ckpt_path), vector=vector)
    print(json.dumps(out, indent=2))
