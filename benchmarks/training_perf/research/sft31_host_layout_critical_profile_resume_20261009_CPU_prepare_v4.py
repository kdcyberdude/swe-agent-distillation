"""Append only: scoped31B observer-cap repair and held six CPU readouts."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
STEM = 'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_critical_profile_resume_20261008_v3'
QUEUES = JOB.parent
started = time.monotonic()
assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 256*2**20


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


old_reader = HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v3.py'
new_reader = HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v4.py'
assert sha(old_reader) == 'ba3e21b822daf2e949c2ad1bc41836216a592360b2f77c02cc5db730bc3a641d'
old = old_reader.read_text()
seam = "    joined=inspect.getsource(causal.causal_profile).replace('E2B/critical/','SFT31/critical/')\n"
replacement = seam + (
    "    require(inspect.getsource(worker.install).count(\"require(len(calls) < 16384\") == 1, 'Exact pinned large observer call cap')\n"
    "    require(joined.count('len(calls)<=4096') == 1, 'Unique original E2B call cap seam')\n"
    "    joined=joined.replace('len(calls)<=4096', 'len(calls)<=16384', 1)\n")
routes = [(seam,replacement),('readout-preparation-v3.json','readout-preparation-v4.json'),
    ('readout-admitted-plan-v3.json','readout-admitted-plan-v4.json'),
    ("f'rank{a.rank}-result-v3.json'", "f'rank{a.rank}-result-v4.json'")]
new = old
for a,b in routes:
    assert new.count(a)==1
    new=new.replace(a,b,1)
inverse=new
for a,b in reversed(routes):inverse=inverse.replace(b,a,1)
assert inverse==old
ast.parse(new)
with new_reader.open('x') as stream:stream.write(new)

causal_path=HERE/'e2b_sft_critical_path_profile_readout_v3_resume_20261008.py'
causal=causal_path.read_text()
function=next(n for n in ast.parse(causal).body if isinstance(n,ast.FunctionDef) and n.name=='causal_profile')
gate=ast.get_source_segment(causal,function).splitlines()[1].strip()
assert gate.count('len(calls)<=4096')==1
def require(ok,message):
    if not ok:raise ValueError(message)
scope={'require':require}
exec('def gate(companion):\n    '+gate+'\n',scope)
original_gate=scope['gate']
exec('def gate(companion):\n    '+gate.replace('len(calls)<=4096','len(calls)<=16384',1)+'\n',scope)
fixed_gate=scope['gate']
def rejected(fn,arg):
    try:fn(arg)
    except ValueError:return True
    return False
evidence={str(old_reader):sha(old_reader),str(causal_path):sha(causal_path)}
companions=[];failures=[]
for rank in range(6):
    path=JOB/'worker'/f'rank{rank}.critical-modules.json';c=read(path);calls=c['module_calls']
    assert c['rank']==rank and c['original_methods_restored'] is True and c['trace_bytes']<=512*2**20
    assert c['tensor_values_captured']==c['tensor_references_retained']==0
    mlps=[m for m in c['module_properties'] if m['module_class']=='RecomputedMLP']
    assert len(mlps)==60 and {m['module_name'] for m in mlps}=={f'text_model.layers.{i}.mlp' for i in range(60)}
    assert len(calls)==8078 and len({x['label'] for x in calls})==len(calls)
    assert [x['ordinal'] for x in calls]==list(range(len(calls)))
    assert all(x['rank']==rank and x['repetition']==1 and x['source_phase'] in ('forward','backward') for x in calls)
    assert original_gate is not fixed_gate and rejected(original_gate,c)
    fixed_gate(c)
    broken={'module_calls':[dict(x) for x in calls]};broken['module_calls'][1]['ordinal']=0
    assert rejected(fixed_gate,broken)
    companions.append({'rank':rank,'path':str(path),'sha256':sha(path),'calls':len(calls),
        'class_counts':dict(Counter(x['module_class'] for x in calls)),'original_gate_rejects':True,
        'new_scoped_gate_accepts':True,'duplicate_ordinal_rejected':True,'exact60_MLP_paths':True})
    evidence[str(path)]=sha(path)
    q=QUEUES/f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261008_v3'
    receipt=read(q/'receipt.json');log=(q/'log.txt').read_text()
    assert receipt['exit_code']==1 and receipt['timed_out'] is False and 'ValueError: Bounded unique module calls' in log
    failures.append({'rank':rank,'job':str(q),'exit_code':1,'wall_seconds':receipt['wall_seconds'],
        'first_local_error':'ValueError: Bounded unique module calls'})
    for name in ('job.json','receipt.json','log.txt'):evidence[str(q/name)]=sha(q/name)
assert rejected(fixed_gate,{'module_calls':[{'ordinal':i} for i in range(16385)]})
fixed_gate({'module_calls':[{'ordinal':i} for i in range(16384)]})
proof_path=HERE/(STEM+'readout-source-proof-v4.json')
proof={'status':'SOURCE_INVERSE_AND_ACTUAL_COMPANION_CALL_GATE_PASS','scope':'No trace parsing or framework import; no timeline/numerical/bandwidth qualification',
    'old_reader':{'path':str(old_reader),'sha256':sha(old_reader)},'new_reader':{'path':str(new_reader),'sha256':sha(new_reader)},
    'source_routes':[{'old':a,'new':b} for a,b in routes],'exact_inverse':True,
    'original_E2B_cap_unchanged':True,'new_scope':'Only current source-pinned31B full-update observer, whose producer already declares16384 calls',
    'all_other_coverage_source_archive_state_cache_lease_gates_unchanged':True,'companions':companions,'retained_v3_failures':failures,
    'cap16384_accepts_and16385_rejects':True,'source_sha256':evidence,
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started}}
write(proof_path,proof)
old_prep=HERE/(STEM+'readout-preparation-v3.json');prep=read(old_prep)
qualified=Path(prep['qualification_output']);qualified_sha=sha(qualified)
assert qualified_sha=='7565401e3326bec075edad579767bf8f8ff92b37c3fe0298faae9d4fb09d04af'
prep.update(schema='held_complete_update_profile_CPU_readout_v4',maximum_CPU_readout_cost_seconds=720,
    phase_order='Reuse exact already-earned GPU C0 and CPU qualification C0 unchanged; six append-only trace phases only.',
    rank_outputs=[str(HERE/(STEM+f'rank{rank}-result-v4.json')) for rank in range(6)],
    reader={'path':str(new_reader),'sha256':sha(new_reader)})
prep['source_sha256']={**prep['source_sha256'],**evidence,str(qualified):qualified_sha,str(old_prep):sha(old_prep),
    str(new_reader):sha(new_reader),str(Path(__file__).resolve()):sha(__file__),str(proof_path):sha(proof_path)}
prep_path=HERE/(STEM+'readout-preparation-v4.json');write(prep_path,prep)
manifests=[]
for rank in range(6):
    mf=read(QUEUES/f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261008_v3/job.json')
    cmd=mf['command'];cmd[1]=str(new_reader);cmd[cmd.index('--plan')+1]=str(HERE/(STEM+'readout-admitted-plan-v4.json'))
    cmd[cmd.index('--output')+1]=prep['rank_outputs'][rank]
    mf.update(label=f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261009_v4',
        default_off=True,dispatch_allowed=False,hold_reason='Fresh root review/AP/source archive required; no raw trace read by preparation',
        source_sha256={**prep['source_sha256'],str(prep_path):sha(prep_path)})
    path=HERE/(STEM+f'rank{rank}-readout-manifest-v4.json');write(path,mf);manifests.append({'path':str(path),'sha256':sha(path)})
ready={'status':'HELD_SIX_CPU_TRACE_READERS_NO_DISPATCH','reader':prep['reader'],'preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'proof':{'path':str(proof_path),'sha256':sha(proof_path)},'manifests':manifests,
    'resources':prep['resources'],'total_queue_cost_seconds':720,'qualification_reused':{'path':str(qualified),'sha256':qualified_sha},
    'root_binding':'AP={**prep, default_off=False,dispatch_allowed=True,operation=original v3 retain binding,root_source_admission=review link}; APsource={**prep_source,prepPATH:prepSHA,reviewPATH:reviewSHA,originalGPUAP:originalGPUAPSHA,originalGPUMF:originalGPUMFSHA}. Each MF uses APsource plus APpath:APsha and transitions held flags only; all other fields unchanged.',
    'CPU_source_preparation_receipt':proof['CPU']}
ready_path=HERE/(STEM+'readout-ready-v4.json');write(ready_path,ready)
print(json.dumps({'ready':str(ready_path),'ready_sha256':sha(ready_path),'preparation_SHA':sha(prep_path),
    'reader_SHA':sha(new_reader),'proof_SHA':sha(proof_path),'CPU':proof['CPU']}))
