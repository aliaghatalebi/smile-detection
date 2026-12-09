import argparse
import json
from pathlib import Path

from smile_detection.evaluation.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    out_dir = Path("outputs/reports") / args.checkpoint.parent.name
    print(json.dumps(evaluate_checkpoint(args.checkpoint, args.processed_dir, out_dir), indent=2))


if __name__ == "__main__":
    main()