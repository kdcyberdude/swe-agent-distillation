"""Stop only the root-recorded original recovery collector."""
import argparse
import json
from pathlib import Path
import sys
G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner-path', type=Path, required=True)
    args = parser.parse_args()
    assert args.owner_path.resolve() == G / 'experiments/REAL5K6CAPTURERECOVERYV2/parent_owned_v1.json'
    owner = json.loads(args.owner_path.read_text())
    assert owner['unit'] == 'grpo-lab-real5k6capturerecovery-v1.service'
    print(json.dumps({'stop_result': p.stop_owned(p.Ops(), owner)}))
