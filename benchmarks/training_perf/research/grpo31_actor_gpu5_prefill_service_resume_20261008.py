"""Original GPU5 service; original V2 full-prefill request and numeric observer."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_service_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='b474924445e1737e510ccaceb8d0361c511bb6ebe55260d8624273d1320da51d':
    raise ValueError('Frozen GPU5 service changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'grpo31_actor_gpu5_site_resume_20261008':'grpo31_actor_gpu5_prefill_site_resume_20261008',
    'single5090_capacity_numeric_v3.py':'single5090_capacity_numeric_v2.py',
    'grpo31_current_balanced_capacity_result_v1':'grpo31_current_full_prefill_capacity_result_v1',
    'actual_current31b_balanced_capacity_pass':'actual_current31b_full_prefill_capacity_pass',
}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(core_import=0,numeric_import=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import) and len(node.names)==1:
        if node.names[0].name=='grpo31_actor_gpu5_core_resume_20261008':
            node.names[0].name='grpo31_actor_gpu5_prefill_core_resume_20261008';SEAMS['core_import']+=1
        elif node.names[0].name=='single5090_capacity_numeric_v3':
            node.names[0].name='single5090_capacity_numeric_v2';SEAMS['numeric_import']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact full-prefill service seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
_source_pins=source_pins
_build=build


def source_pins():
    pins=_source_pins()
    for name in ('grpo31_actor_gpu5_phase_v2_resume_20261008.py','grpo31_actor_gpu5_phase_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_phase_resume_20261008.py'):
        path=Path(__file__).with_name(name);pins[str(path.relative_to(d.ROOT))]=d.sha(path)
    path=d.LAB/'orchestration/resume_frozen_compactor_actor_parent_v1.py'
    pins[str(path.relative_to(d.ROOT))]=d.sha(path)
    return pins


def build(role,identity,port,authorized=False):
    d.require(role=='actor','GPU5 full-prefill source packet is actor-only')
    return _build(role,identity,port,authorized)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true',required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args();worker(args.manifest.resolve())
