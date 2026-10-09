"""Original strict genuine readout with every bounded episode memory row checked."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_readout_v2_resume_20261008 as prior
PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='1bfa6278368927b90611e63d81428549f6767cb286f165b483b84cedea60e555':
    raise ValueError('Frozen affinity readout changed')
service_affinity_gate=prior.service_affinity_gate
episode_affinity_gate=prior.episode_affinity_gate


def numeric_episode_gate(binding,capacity):
    import json
    actor=binding['acting'];workers=actor['workers']
    if len(workers)!=1:raise ValueError('One genuine actor memory stream required')
    pid=workers[0]['pid'];owner=actor['original_service_owner']
    path=Path(actor['artifact_root'])/f'numeric-memory-{pid}.jsonl'
    if not 0<path.stat().st_size<=160*2**20:raise ValueError('Genuine observer file-byte budget differs')
    prefix=json.loads((Path(actor['artifact_root'])/'capacity/numeric-memory-snapshot.json').read_text())
    count=0;minimum=None;phases={}
    with path.open('rb') as stream:
        for raw in stream:
            if len(raw)>4096 or count>=131072:raise ValueError('Genuine observer row budget differs')
            row=json.loads(raw)
            if (row['sequence']!=count or row['resident_pid']!=pid or row['invocation_id']!=owner['invocation_id']
                or row['physical_gpu_index']!=5 or row['visible_cuda_device']!=0 or row['reserve_bytes']!=2*2**30
                or row['torch_device_uuid_diagnostic'].removeprefix('GPU-')!=capacity['actual_GPU_mapping'][0].strip().removeprefix('GPU-')
                or row['conservative_free_at_peak_reserved_bytes']<2*2**30
                or row['policy_density_qualified'] is not False or row['optimizer_admission'] is not False
                or row['phase'] not in ('load_model','initialize_kv_cache','capture_model','execute_model')):
                raise ValueError('Every genuine observer row needs original PID/epoch/device/reserve scope')
            if count<len(prefix) and row!=prefix[count]:raise ValueError('Same-epoch capacity memory prefix changed')
            minimum=row['conservative_free_at_peak_reserved_bytes'] if minimum is None else min(minimum,row['conservative_free_at_peak_reserved_bytes'])
            phases[row['phase']]=phases.get(row['phase'],0)+1;count+=1
    if count<len(prefix) or phases.get('load_model')!=1 or capacity['min_peak_free_bound_bytes']<2*2**30:
        raise ValueError('Complete capacity memory prefix and sole model load required')
    return dict(path=str(path),sha256=sha(path),rows=count,bytes=path.stat().st_size,phase_counts=phases,
        capacity_prefix_rows=len(prefix),min_peak_free_bound_bytes=minimum,row_limit=131072,byte_limit=160*2**20,
        every_row_PID_epoch_device_reserve_checked=True,DRAM_or_PCIe_bytes_measured=False)


_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v4':'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v5',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json':'grpo31-genuine-episode-resume-20261008-admitted-plan-v5.json',
    'grpo31-genuine-episode-resume-20261008-preparation-v3.json':'grpo31-genuine-episode-resume-20261008-preparation-v4.json',
    'grpo31-genuine-episode-resume-20261008-manifest-preparation-v3.json':'grpo31-genuine-episode-resume-20261008-manifest-preparation-v4.json',
    'grpo31-genuine-episode-resume-20261008-readout-preparation-v2.json':'grpo31-genuine-episode-resume-20261008-readout-preparation-v3.json',
    'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v3.json':'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v4.json',
    'grpo31_genuine_supervisor_v3_resume_20261008.py':'grpo31_genuine_supervisor_v4_resume_20261008.py'}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(authority=0,numeric_gate=0,numeric_result=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='grpo31_genuine_authority_resume_20261008':alias.name='grpo31_genuine_authority_v2_resume_20261008';SEAMS['authority']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='assess':
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Assign) and ast.unparse(statement).startswith('actual_capacity = authority.full_prefill_gate('):
                node.body[index+1:index+1]=ast.parse('numeric_memory=numeric_episode_gate(binding,actual_capacity)').body
                SEAMS['numeric_gate']+=1;break
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='dict' and any(k.arg=='schema' and isinstance(k.value,ast.Constant)
        and k.value.value=='grpo31_genuine_one_episode_independent_readout_v1' for k in node.keywords):
        node.keywords.append(ast.keyword(arg='episode_numeric_memory',value=ast.Name(id='numeric_memory',ctx=ast.Load())));SEAMS['numeric_result']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact fresh readout routes/all-row gate differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
