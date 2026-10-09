"""Original PP1/PP3 serving math, fresh source scope and 3300+30s hard limits."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_prefill_service_resume_20261008 as prior


def service_tree(tree):
    tree=copy.deepcopy(tree);counts=dict(core=0,site=0,lifetime=0,stop=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='grpo31_actor_gpu5_prefill_core_resume_20261008':
            node.names[0].name='grpo31_genuine_authority_resume_20261008';counts['core']+=1
        if isinstance(node,ast.Constant) and node.value=='grpo31_actor_gpu5_prefill_site_resume_20261008':
            node.value='grpo31_genuine_site_resume_20261008';counts['site']+=1
        if isinstance(node,ast.IfExp) and ast.unparse(node)=="840 if role == 'actor' else 900":
            node.body.value=3300;node.orelse.value=3300;counts['lifetime']+=1
        if isinstance(node,ast.keyword) and node.arg=='timeout_stop_seconds':
            if ast.literal_eval(node.value)!=20:raise ValueError('Frozen original stop changed')
            node.value=ast.Constant(30);counts['stop']+=1
    if any(value!=1 for value in counts.values()):raise ValueError('Exact dual service seams differ: '+str(counts))
    return ast.fix_missing_locations(tree),counts


_tree,SEAMS=service_tree(prior._tree)
exec(compile(_tree,str(Path(prior.__file__)),'exec'),globals())
_build=build
_source_pins=source_pins


def source_pins():
    pins=_source_pins()
    for name in ('grpo31_genuine_authority_resume_20261008.py','grpo31_genuine_service_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_service_resume_20261008.py','grpo31_actor_gpu5_prefill_core_resume_20261008.py',
        'grpo31_actor_gpu5_service_resume_20261008.py','grpo31_actor_gpu5_core_resume_20261008.py'):
        path=Path(__file__).with_name(name);pins[str(path.relative_to(d.ROOT))]=d.sha(path)
    path=d.LAB/'orchestration/resume_frozen_compactor_actor_parent_v1.py'
    pins[str(path.relative_to(d.ROOT))]=d.sha(path)
    return pins


def build(role,identity,port,authorized=False):
    m=_build(role,identity,port,authorized)
    m['source_sha256'].update(d.read(d.PLAN)['source_sha256'])
    m['source_sha256'][str(d.PLAN.relative_to(d.ROOT))]=d.sha(d.PLAN)
    m.update(genuine_episode_source_eligible=True,full_cycle_admission=False)
    return m


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--manifest',type=Path);args=parser.parse_args()
    if not args.worker:print('{"status":"DEFAULT_OFF","GPU_calls":0,"service_launches":0}')
    else:worker(args.manifest.resolve())
