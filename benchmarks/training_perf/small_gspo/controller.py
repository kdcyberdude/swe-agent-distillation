"""Stable queue ingress; run code and inputs come from the immutable plan."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(HERE / 'rl_baselines'), str(HERE)]
    spec = importlib.util.spec_from_file_location('small_gspo_container_controller', HERE / 'rl_baselines/controller.py')
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    raise SystemExit(controller.run(json.loads(args.plan.read_text()), args.output.resolve()))
