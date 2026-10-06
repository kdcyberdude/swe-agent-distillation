"""Stop only the root-recorded original matched-cast collector invocation."""
import argparse
import json
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as parent

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner-path', type=Path, required=True)
    args = parser.parse_args()
    assert args.owner_path.resolve() == LAB / 'experiments/REAL5K6MATCHEDCASTV1/parent_owned_v1.json'
    owner = json.loads(args.owner_path.read_text())
    assert owner['unit'] == 'grpo-lab-real5k6matchedcastv1.service'
    print(json.dumps({'stop_result': parent.stop_owned(parent.Ops(), owner)}))
