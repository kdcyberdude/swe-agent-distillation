"""Reuse the bounded read-only six-GPU Unsloth container admission."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'sft_convergence'))
spec = importlib.util.spec_from_file_location('sft_large_original_controller', HERE.parent/'sft_convergence/controller.py')
original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(original.run(json.loads(args.plan.read_text()), args.output.resolve()))
