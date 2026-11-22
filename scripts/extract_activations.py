"""Phase 2: extract and cache residual-stream activations for the frozen datasets (plan section 5.1).

Local, no API cost. Resumable: re-run after an interruption and it continues where it stopped.

Usage:
  uv run python scripts/extract_activations.py --model all
  uv run python scripts/extract_activations.py --model qwen3-4b --datasets factorial
"""

from __future__ import annotations

import argparse
import gc

import torch

from eap.activations import DATASETS, extract
from eap.models import MODELS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", help=f"all or one of: {', '.join(MODELS)}")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    keys = list(MODELS) if args.model == "all" else [args.model]
    for key in keys:
        extract(key, args.datasets, device=args.device)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    print("Done.")


if __name__ == "__main__":
    main()
