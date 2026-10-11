"""Create-only root plan/manifest assembly; never executes or enqueues an operation."""
import argparse, hashlib, json, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-first-local-attention-operation-root-prep-resume-20261011-'
CAPTURE='sft31-current-first-local-attention-reference-resume-20261011-'
PREP=HERE/(PREFIX+'operation-preparation-v2.json')
ENTRY=HERE/(PREFIX+'operation-v2.py')
PREP_SHA='d6da8a6b87fbb5af6ede87cebd90b50c18a7808c33e490f4a0bf89a6dc3e0304'
WORKER_SHA='7fdbeeabd7a8861dd9f2f59d100313689fa345aabc7c57dded13f9994ed992d9'

def require(ok,message):
    if not ok: raise ValueError(message)

def encode(value): return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def ref(path,data): return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def small(reference):
    p=Path(reference['path']);require(set(reference)=={'path','bytes','sha256'} and p.is_absolute()
        and p.resolve()==p and not p.is_symlink() and p.is_file()
        and p.stat().st_size==reference['bytes']<=2**20,'Canonical bounded pinned root metadata')
    data=p.read_bytes();require(len(data)==reference['bytes'] and hashlib.sha256(data).hexdigest()==reference['sha256'],'Pinned root input SHA')
    return json.loads(data)

def construct(inputs,records,prep,worker,now,boot):
    """Pure construction uses exactly the records the frozen operation will read."""
    physical=inputs['physical_GPU'];require(physical in (4,5),'Producing GPU5 first; GPU4 conditional only')
    review,cost,authority,capture,closure=(records[k] for k in
        ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure'))
    label=f'sft31_current_first_local_attention_same_input_operation_resume_20261011_gpu{physical}_v2'
    path=HERE/(PREFIX+f'root-plan-gpu{physical}-v2.json')
    output=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'
    require(inputs['root_authorized'] is True,'Explicit root-only input')
    require(inputs['schema']=='sft31_root_first_local_attention_operation_inputs_v1'
        and inputs['preparation']['path']==str(PREP) and inputs['preparation']['sha256']==PREP_SHA
        and worker==dict(path=str(ENTRY),bytes=prep['operation_worker']['bytes'],sha256=WORKER_SHA)
        and prep['default_off'] is True and prep['dispatch_allowed'] is False
        and review['source_review_passed'] is True and review['blockers']==[]
        and review['reviewed_source_sha256']==prep['source_sha256'] and len(prep['source_sha256'])==724
        and review.get('root_complete_source_rehash_passed') is True
        and cost['approved'] is True and cost['contract']==prep['operation_contract'],'Exact723 source and separately declared operation cost')
    require(authority['root_authorized'] is True and authority['job_label']==label
        and authority['worker']==worker and authority['cost']==inputs['cost']
        and authority['GPU_physical']==physical and authority['GPU_UUID']==inputs['GPU_UUID']
        and authority['boot_id']==boot and authority['excluded_GPU6'] is True and authority['exclusive_pair_screen'] is True
        and authority['current_owner_and_lease_check_passed'] is True
        and prep['operation_entry_recovery']['arithmetic_changed'] is False
        and 0<=now-authority['checked_monotonic_ns']<=60*10**9,'Fresh root owner/lease authority; runtime inherits GPU EX lock')
    require(capture['schema']=='sft31_current_first_local_attention_capture_v1' and capture['selected'] is True
        and capture['arm']=='candidate' and capture['rank']==5 and capture['target_original_example_index']==4
        and capture['actual_productive_updates']==1 and capture['phases']==['forward','backward']*2
        and capture['capture_observer_source_sha256']==prep['source_sha256'][str(HERE/(CAPTURE+'observer-v1.py'))]
        and capture['captured_tensor_bytes']==319881216 and capture['same_forward_saved_QKV_VJP'] is True
        and closure['schema']=='sft31_current_first_local_attention_capture_metadata_closure_v1'
        and closure['passed'] is True and closure['metadata_only'] is True and closure['payload_bytes_read']==0
        and closure['parent_C0_exit_code']==1 and closure['child_exit_code']==0 and closure['parent_job_success'] is False
        and closure['metadata_postcheck_recovery'] is True and closure['raw_records_modified'] is False
        and closure['selected_rank']==5 and closure['actual_productive_updates']==1 and closure['components']==16
        and closure['payload']==capture['payload'] and closure['capture_metadata']==inputs['capture_metadata']
        and closure['all_six_native_communicators_destroyed'] is True
        and closure['numerical_qualified'] is False and closure['performance_qualified'] is False,
        'Exact recovered failed-parent capture; no generic failure exception')
    require(physical==5 or (inputs.get('producing_GPU_repeat_passed') is True
        and records['producing_GPU_repeat']['GPU_UUID']==capture['GPU_UUID']
        and records['producing_GPU_repeat']['capture_metadata']==inputs['capture_metadata']
        and records['producing_GPU_repeat']['independent_payload_hash'] is True
        and [case['layer'] for case in records['producing_GPU_repeat']['cases']]==[0,1]
        and all(case['current_vs_captured'][name]['exact'] is True for case in records['producing_GPU_repeat']['cases']
            for name in ('Y','gQ','gK','gV'))),'GPU4 conditional on exact producing-card GF repeat')
    plan=dict(schema='sft31_root_admitted_first_local_attention_operation_v1',default_off=False,dispatch_allowed=True,
        worker=worker,preparation=inputs['preparation'],contract=prep['operation_contract'],job_label=label,
        GPU_UUID=inputs['GPU_UUID'],capture_payload=capture['payload'],
        **{k:inputs[k] for k in ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')})
    data=encode(plan);digest=hashlib.sha256(data).hexdigest()
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ENTRY),'--run','--plan',str(path),'--plan-sha',digest,'--output',str(output)]
    sources={**prep['source_sha256'],inputs['preparation']['path']:PREP_SHA,str(path):digest,
        **{inputs[k]['path']:inputs[k]['sha256'] for k in ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')}}
    job=dict(label=label,kind='diagnostic',diagnostic_timing=True,command=command,gpus=[physical],
        cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=240,max_gpu_memory_mib={str(physical):4096},
        environment=dict(CUBLAS_WORKSPACE_CONFIG=':4096:8'),source_sha256=sources,
        decision='Same represented attention QKV/gO GF repeat, original replica32 VJP and FP32 diagnostic; all qualification held.')
    return path,data,HERE/(PREFIX+f'root-manifest-gpu{physical}-v2.json'),encode(job)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--assemble',action='store_true');parser.add_argument('--inputs',type=Path)
    args=parser.parse_args()
    if not args.assemble: print('{"default_off":true,"GPU_service_queue_calls":0}');return
    require(args.inputs and args.inputs.is_absolute() and args.inputs.resolve()==args.inputs
        and not args.inputs.is_symlink() and args.inputs.is_file() and args.inputs.stat().st_size<=2**20
        and args.inputs.parent==HERE and args.inputs.name.startswith(PREFIX+'root-inputs-'),'Exact bounded root-issued input namespace')
    inputs=small(ref(args.inputs,args.inputs.read_bytes()))
    prep=small(inputs['preparation']);records={k:small(inputs[k]) for k in
        ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')}
    if inputs['physical_GPU']==4:records['producing_GPU_repeat']=small(inputs['producing_GPU_repeat'])
    raw=ENTRY.read_bytes();require(hashlib.sha256(raw).hexdigest()==WORKER_SHA,'Frozen operation worker')
    products=construct(inputs,records,prep,ref(ENTRY,raw),time.monotonic_ns(),Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    require(not products[0].exists() and not products[2].exists(),'Create-only operation products')
    for path,data in ((products[0],products[1]),(products[2],products[3])):
        with path.open('xb') as handle:handle.write(data)
    print(json.dumps(dict(plan=ref(products[0],products[1]),manifest=ref(products[2],products[3]),enqueued=False)))

if __name__=='__main__':main()
