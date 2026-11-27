"""Download the published Keras model artifact into models/model.keras."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import MODEL_PATH, MODEL_URL, ensure_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Destination model path")
    parser.add_argument("--url", default=MODEL_URL, help="Release asset URL")
    args = parser.parse_args()
    path = ensure_model(args.output, args.url)
    print(f"Model available at {path}")


if __name__ == "__main__":
    main()
