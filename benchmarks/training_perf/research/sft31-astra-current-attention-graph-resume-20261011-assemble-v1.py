"""Create-only root graph-operation assembly; no authority, queue or lease calls."""
import argparse
import hashlib
import json
from pathlib import Path
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P='sft31-astra-current-attention-graph-resume-20261011-'
PREP=HERE/(P+'preparation-v1.json');ENTRY=HERE/(P+'operation-v1.py')
REFS=('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')
def require(ok,message):
    if not ok:raise ValueError(message)
def encoded(x):return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def pinned(ref):
    p=Path(ref['path']);require(p.is_absolute() and p.resolve()==p and p.is_file() and not p.is_symlink() and p.stat().st_size==ref['bytes']<=2**20,'Bounded canonical root metadata')
    raw=p.read_bytes();require(sha(raw)==ref['sha256'],'Root-issued pin');return json.loads(raw)
def construct(inputs):
    prep=pinned(inputs['preparation']);records={key:pinned(inputs[key]) for key in REFS}
    worker=dict(path=str(ENTRY),bytes=ENTRY.stat().st_size,sha256=sha(ENTRY.read_bytes()))
    require(inputs['root_authorized'] is True and inputs['preparation']['path']==str(PREP)
        and prep['default_off'] is True and prep['dispatch_allowed'] is False,'Explicit root assembly input')
    authority=records['current_authority'];physical=authority['GPU_physical']
    require(physical in (4,5),'Isolated existing fixture screen on physical4 or5; GPU6 excluded')
    label=f'sft31_astra_current_attention_graph_resume_20261011_gpu{physical}_v1'
    require(records['source_review']['source_review_passed'] is True and records['source_review']['blockers']==[]
        and records['source_review']['reviewed_source_sha256']==prep['source_sha256']
        and records['cost']['approved'] is True and records['cost']['contract']==prep['operation_contract'],'Exact new source/cost review')
    require(authority['root_authorized'] is True and authority['job_label']==label and authority['worker']==worker
        and authority['cost']==inputs['cost'] and authority['current_owner_and_lease_check_passed'] is True
        and authority['excluded_GPU6'] is True and authority['exclusive_pair_screen'] is True
        and authority['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and 0<=time.monotonic_ns()-authority['checked_monotonic_ns']<=60*10**9,'Fresh root-issued source-bound owner/lease authority')
    capture=records['capture_metadata'];closure=records['capture_metadata_closure']
    require(capture['same_forward_saved_QKV_VJP'] is True and capture['target_original_example_index']==4
        and capture['actual_productive_updates']==1 and closure['passed'] is True
        and closure['capture_metadata']==inputs['capture_metadata'] and closure['payload']==capture['payload'],'Existing retained actual same-forward fixture only')
    path=HERE/(P+f'root-plan-gpu{physical}-v1.json')
    output=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'
    plan=dict(schema='sft31_root_admitted_first_local_attention_operation_v1',default_off=False,dispatch_allowed=True,
        worker=worker,preparation=inputs['preparation'],contract=prep['operation_contract'],job_label=label,
        GPU_UUID=authority['GPU_UUID'],capture_payload=capture['payload'],**{key:inputs[key] for key in REFS})
    raw=encoded(plan);digest=sha(raw)
    sources={**prep['source_sha256'],inputs['preparation']['path']:inputs['preparation']['sha256'],str(path):digest,
        **{inputs[key]['path']:inputs[key]['sha256'] for key in REFS}}
    job=dict(label=label,kind='diagnostic',diagnostic_timing=True,gpus=[physical],cpu_threads=1,worker_threads=1,
        max_ram_gib=4,timeout_seconds=180,max_gpu_memory_mib={str(physical):4096},
        decision='Current exact-core CUDA graph local1627 operation screen: include static input copies and owned output clones; no training/MFU promotion.',
        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},source_sha256=sources,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ENTRY),'--run','--plan',str(path),'--plan-sha',digest,'--output','{output}'])
    return path,raw,HERE/(P+f'root-manifest-gpu{physical}-v1.json'),job

def main():
    p=argparse.ArgumentParser();p.add_argument('--assemble',action='store_true');p.add_argument('--inputs',type=Path);args=p.parse_args()
    if not args.assemble:print('{"default_off":true,"authority_issued":false,"queue_calls":0}');return
    plan,raw,manifest,job=construct(json.loads(args.inputs.read_text()))
    with plan.open('xb') as f:f.write(raw)
    with manifest.open('xb') as f:f.write(encoded(job))
    print(json.dumps({'plan':str(plan),'manifest':str(manifest),'queue_calls':0,'authority_issued':False}))
if __name__=='__main__':main()
