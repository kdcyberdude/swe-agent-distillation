"""Pure root packet assembly: consumes existing authority; no queue/lease issuance."""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
P='sft31-astra-current-profile-resume-20261011-'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def construct(inputs):
    path=HERE/(P+'worker-v2.py')
    spec=importlib.util.spec_from_file_location('bounded_profile_worker',path)
    w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
    prep=w.metadata(w.PREP)
    w.require(set(inputs)=={'root_source_review','root_cost','current_authority'},'Exactly root-issued review/cost/authority refs')
    for ref in inputs.values():w.pinned(ref)
    earned=w.pinned(prep['arms']['candidate']['AP'])
    plan=deepcopy(earned)
    plan.update(schema='sft31_root_admitted_numerical_capture_v1',job_label=prep['arms']['candidate']['job_label'],
        budget=w.profile_budget(earned),resource_proposal=w.profile_resources(earned),
        numerical_capture={'contract':prep['capture_contract'],**inputs},
        source_sha256={**earned['source_sha256'],**prep['owned_source_sha256'],str(w.PREP):sha(w.PREP),
            **{ref['path']:ref['sha256'] for ref in inputs.values()}})
    return w,plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--inputs',type=Path);args=p.parse_args()
    if not args.run:print('{"default_off":true,"queue_calls":0,"authority_issued":false}');return
    w,plan=construct(json.loads(args.inputs.read_text()))
    ap=w.APS['candidate']
    # Create-only; admission is checked immediately. Failed admission is retained.
    with ap.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    w.admission(ap)
    mf=json.loads((HERE/(P+'queue-manifest-PREP-v2.json')).read_text())
    mf['source_sha256']={**plan['source_sha256'],str(ap):sha(ap)}
    target=HERE/(P+'queue-manifest-admitted-v2.json')
    with target.open('x') as f:json.dump(mf,f,indent=2);f.write('\n')
    print(json.dumps({'AP':str(ap),'manifest':str(target),'queue_calls':0,'authority_issued':False}))
if __name__=='__main__':main()
