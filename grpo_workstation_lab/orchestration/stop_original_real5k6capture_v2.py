"""Stop only the recorded original collector invocation."""
import argparse,json
from pathlib import Path
import sys
G=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--owner-path',type=Path,required=True);args=a.parse_args()
    assert args.owner_path.resolve()==G/'experiments/REAL5K6CAPTUREV2/parent_owned_v1.json'
    owner=json.loads(args.owner_path.read_text());assert owner['unit']=='grpo-lab-real5k6capture-v2.service'
    print(json.dumps({'stop_result':p.stop_owned(p.Ops(),owner)}))
