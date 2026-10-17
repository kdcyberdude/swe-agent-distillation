"""Native QAT PP6 screen assigning more layers to the three measured 5090s."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Physical order is 5090,5090,4090,4090,4090,5090. This keeps six
    # stages and native W4A16 arithmetic; output/quality still need validation.
    partition = [14, 14, 6, 6, 6, 14]
    os.environ["VLLM_PP_LAYER_PARTITION"] = ",".join(map(str, partition))
    worker = Path(__file__).with_name("inference_bench.py")
    sys.argv = [str(worker), "suite", "--models", "large", "--output", str(args.output)]
    try:
        runpy.run_path(str(worker), run_name="__main__")
    finally:
        if args.output.is_dir():
            (args.output / "partition.json").write_text(json.dumps({
                "layers_per_stage": partition,
                "scope": "Native PP6 candidate; not a Mirage kernel or quality-qualified result",
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
