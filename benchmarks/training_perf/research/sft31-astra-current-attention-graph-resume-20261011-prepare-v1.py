"""CPU44 named-source preparation; no Torch/model/payload/queue/lease access."""
from copy import deepcopy
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P='sft31-astra-current-attention-graph-resume-20261011-'
OLD=HERE/'sft31-current-first-local-attention-operation-root-prep-resume-20261011-operation-preparation-v2.json'
def ref(path):
    raw=path.read_bytes()
    if len(raw)>2**20:raise ValueError('Compact named source/metadata cap')
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path):
    s=importlib.util.spec_from_file_location('graph_prepare',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    assert os.sched_getaffinity(0)=={44}
    prior=json.loads(OLD.read_text());proof=load(HERE/(P+'source-proof-v1.py')).prove()
    worker=HERE/(P+'operation-v1.py')
    own=[HERE/(P+s) for s in ('candidate-v1.py','operation-v1.py','assemble-v1.py','source-proof-v1.py','prepare-v1.py','guide-v1.md')]
    source_refs={str(p):ref(p) for p in own+[OLD]}
    registry={**prior['source_sha256'],**{p:r['sha256'] for p,r in source_refs.items()}}
    assert sum(Path(p).stat().st_size for p in registry)<=64*2**20
    contract=dict(schema='sft31_current_exact_GF_graph_operation_contract_v1',physical_GPUs_allowed=[4,5],excluded_GPU6=True,
        CPU_threads=1,RAM_bytes=4*2**30,GPU_allocator_bytes_max=4*2**30,seconds_max=180,
        source_bytes_max=64*2**20,source_single_bytes_max=16*2**20,payload_bytes_max=384*2**20,
        payload_read_passes=1,report_bytes_max=2**20,metadata_single_bytes_max=2**20,
        original_fixture_layers=[0,1],timed_fixture_layer=0,window=1024,input_tokens=1627,
        phases=['forward','vjp'],max_graph_keys=2,warmups_per_capture=2,capture_invocations_per_key=1,
        timing_pairs_per_phase=7,timing_order='alternating native/graph',pre_timing_warmups_per_arm=1,
        input_copies_and_owned_output_clones_in_timing=True,autocast=False,
        same_stream_required=True,shared_graph_pools=False,explicit_prepare_only=True,
        original_math_source_sha256=proof['whole_current_math_source_sha256'],
        correctness_contract='Scheduling-only exact repeat expected; report finite/exact/errors separately. Differences hold qualification pending cause, not automatic arithmetic-error attribution.',
        preparation_ledger_delta=0,logical_replay_ledger_delta='Exactly one observed native capture delta',
        same_represented_inputs_and_incoming_required=True,restore_original_capture_input_strides=True,FP32_reference_recomputed=False,training_run=False,
        numerical_qualification=False,training_quality_qualification=False,E2E_performance_qualification=False)
    profile=HERE/'sft31-astra-current-trace-readout-resume-20261011-complete-v4-v1.json'
    api=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/cuda/graphs.py'
    api_text=api.read_text()
    assert 'class CUDAGraph' in api_text and 'class graph:' in api_text and 'capture_error_mode' in api_text
    prep=dict(schema='sft31_current_attention_graph_preparation_v1',default_off=True,dispatch_allowed=False,
        source_sha256=registry,operation_worker=ref(worker),operation_contract=contract,
        predecessor=ref(OLD),new_source_refs=source_refs,source_preparation=proof,
        compact_profile_evidence=ref(profile),installed_graph_API_source=ref(api),
        decision='Measure whether exact current attention scheduling removes launch gaps with copying and owned-output cost included. No training promotion.',
        remaining_holds=['independent root source review and current GPU lease/cost/authority',
            'actual CUDA capture compatibility/workspace/memory fit','actual same-input numerical and ownership checks',
            'actual isolated forward/VJP time including copy/replay/clone','global/multishape training integration and quality'])
    path=HERE/(P+'preparation-v1.json');path.write_text(json.dumps(prep,indent=2)+'\n')
    # Pure assembly/preflight fixture only: no root authority or AP is written.
    assembler=load(HERE/(P+'assemble-v1.py'));op=load(worker)
    roles=('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')
    refs={key:dict(path=str(HERE/(P+'TEST_ONLY_'+key+'.json')),bytes=1,sha256='0'*64) for key in roles}
    pre_ref=ref(path);worker_ref=ref(worker);now=time.monotonic_ns()
    label='sft31_astra_current_attention_graph_resume_20261011_gpu5_v1'
    capture_record=dict(same_forward_saved_QKV_VJP=True,target_original_example_index=4,actual_productive_updates=1,
        payload=dict(path='/TEST_ONLY_NO_PAYLOAD_READ',bytes=0,sha256='0'*64))
    authority=dict(root_authorized=True,job_label=label,worker=worker_ref,cost=refs['cost'],
        GPU_physical=5,GPU_UUID='TEST_ONLY_UUID',current_owner_and_lease_check_passed=True,
        excluded_GPU6=True,exclusive_pair_screen=True,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),checked_monotonic_ns=now)
    fixture={str(path):prep,refs['source_review']['path']:dict(source_review_passed=True,blockers=[],reviewed_source_sha256=registry),
        refs['cost']['path']:dict(approved=True,contract=contract),refs['current_authority']['path']:authority,
        refs['capture_metadata']['path']:capture_record,refs['capture_metadata_closure']['path']:dict(passed=True,
            capture_metadata=refs['capture_metadata'],payload=capture_record['payload'])}
    assembler.pinned=lambda record:fixture[record['path']]
    plan_path,plan_bytes,_,proposed=assembler.construct(dict(root_authorized=True,preparation=pre_ref,**refs))
    job=json.loads(json.dumps(proposed));plan=json.loads(plan_bytes);digest=hashlib.sha256(plan_bytes).hexdigest()
    canonical=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--run','--plan',str(plan_path),'--plan-sha',digest,'--output',str(canonical)]
    expected_sources={**registry,str(path):pre_ref['sha256'],str(plan_path):digest,**{refs[k]['path']:refs[k]['sha256'] for k in roles}}
    calls=[n for n in ast.walk(ast.parse(op._changed)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='require' and len(n.args)==2 and isinstance(n.args[1],ast.Constant)
        and n.args[1].value=='Exact actual queue command/source/resource contract']
    assert len(calls)==1 and eval(compile(ast.Expression(calls[0].args[0]),'<actual_graph_operation_queue_predicate>','eval'),
        dict(job=job,plan=plan,authority=authority,expected_sources=expected_sources,command=command,canonical=canonical,ENTRY=worker,sys=SimpleNamespace(argv=command[1:])))
    sys.path.insert(0,str(HERE.parent));import gpu_queue
    assert gpu_queue.validate(job,verify_sources=False)==job and 'torch' not in sys.modules
    proof.update(complete_serialized_manifest_actual_queue_predicate_passed=True,actual_gpu_queue_schema_passed=True,
        in_memory_authority_fixture_only=True,AP_written=False,authority_issued=False,queue_calls=0)
    report={**proof,'CPU':44,'threads':1,'RAM_limit_bytes':2**30,'stage_seconds_max':180,
        'source_registry_keys':len(registry),'source_registry_stat_bytes':sum(Path(p).stat().st_size for p in registry),
        'full_source_rehash_deferred_to_root':True,'new_source_metadata_refs':source_refs}
    (HERE/(P+'source-proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='new_source_metadata_refs'}))
if __name__=='__main__':main()
