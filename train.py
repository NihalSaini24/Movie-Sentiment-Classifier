"""Training CLI.

Usage:
  python train.py classical      # Phase 1
  python train.py neural         # Phase 2 (not yet built)
  python train.py transformer    # Phase 3 (not yet built)
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a sentiment classifier on IMDB.")
    parser.add_argument(
        "model",
        choices=["classical", "neural", "transformer"],
        help="Which model to train.",
    )
    args = parser.parse_args()

    if args.model == "classical":
        from src.classical import train_and_save
        train_and_save()
    elif args.model == "neural":
        from src.neural import train_and_save
        train_and_save()
    elif args.model == "transformer":
        from src.transformer import train_and_save
        train_and_save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
