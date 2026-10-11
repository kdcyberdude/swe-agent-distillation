"""Build a held private actor source union; no actual authority or admission."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'

def build():
    total=0
    def ref(path):
        nonlocal total
        path=Path(path).resolve();size=path.stat().st_size
        if size>2*2**20 or total+size>32*2**20:raise ValueError('Named compact source/metadata preparation cap')
        raw=path.read_bytes();total+=len(raw)
        return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    old_path=HERE/'e2b-grpo-private-expand-actor-resume-20261011-preparation-v1.json'
    old_ref=ref(old_path);old=json.loads(old_path.read_text())
    op_path=HERE/'e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-preparation-v2.json'
    op_ref=ref(op_path);operation=json.loads(op_path.read_text())
    result_ref=ref(HERE/'e2b-grpo-B1-base-gemv-fusion-root-resume-20261011-closed-readout-v2.json')
    profile_ref=ref(HERE/'e2b-grpo-native-graph-profile-correlation-fix-resume-20261011-actual-report-v2.json')
    old_runtime=ref(HERE/'e2b-grpo-private-expand-actor-resume-20261011-runtime-v1.py')
    old_worker=ref(HERE/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py')
    source=deepcopy(old['source_sha256'])
    for name,digest in operation['source_sha256'].items():
        if name in source and source[name]!=digest:raise ValueError('Inherited installed source conflict')
        source[name]=digest
    source.update({r['path']:r['sha256'] for r in (old_ref,op_ref,result_ref,profile_ref,old_runtime,old_worker)})
    named={}
    for suffix in ('binding-v1.py','runtime-v1.py','runtime-seams-v1.json','worker-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md','source-cost-v1.json'):
        r=ref(HERE/(PREFIX+suffix));named[r['path']]=r;source[r['path']]=r['sha256']
    vllm=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    for name in ('model_executor/layers/linear.py','lora/layers/base_linear.py','lora/layers/column_parallel_linear.py',
            'lora/ops/triton_ops/lora_kernel_metadata.py','lora/ops/triton_ops/lora_shrink_op.py'):
        r=ref(vllm/name);named[r['path']]=r;source[r['path']]=r['sha256']
    value=deepcopy(old)
    value.update(schema='held_e2b_B1_base_epilogue_actor_source_preparation_v1',source_sha256=source,
        predecessor_preparation=old_ref,predecessor_runtime=old_runtime,predecessor_worker=old_worker,
        operation_preparation=op_ref,fusion_operation_readout=result_ref,native_profile_diagnostic=profile_ref,
        added_source_pins=named,current_source_differences_from_historical=[],source_preparation_bytes=total,
        actual_actor_framework_GPU_model_header_tensor_library_archive_trace_bytes=0,
        fusion_phases=['represented_operands','unprofiled_pair'],GPU_operand_witness_cap_bytes=128*2**20,
        current_B_packing_and_GPU_index_cost_included=True,native_shrink_in_actor_timing=True,
        bound_formula=operation['numerical_policy'],candidate=operation['candidate'],
        source_controls_reused=['Original actor127 predecessor guards and original requests/graph sampler/cleanup',
            'Frozen candidate operation all12 represented synthetic checks; no actor qualification'],
        holds=['Independent actor binding/controller source review','Fresh complete current root authority and sealed exact new source union',
            'Actual Torch Library/fake dispatch/full compiler/graph capture and real geometry eligibility',
            'Actual replay-updated represented operands and predeclared native/candidate FP32 conditioning gate',
            'Separately reviewed numeric prerequisite before fresh unprofiled original request pair',
            'Matched actor gain/fit/sampler quality/K6/whole GRPO cycle remain unqualified'])
    value['runtime_order']=['Original extension before GPUWorker.init_device; constructor wrapper reads capability only after native CUDA device selection',
        'Original classic ctor restored finally; private registered op/methods persist until owned process exit',
        'Original model load completes, then actual model modules register before original profile/capture',
        'Native shrink, current B GPU packing/slot routing, unchanged candidate, optional bounded GPU witnesses',
        'Original pre-request head ordinal baseline; post-request quiescent RPC gate excludes capture-only dummy inputs']
    skeleton=value['root_plan_skeleton'];skeleton.update(schema='e2b_B1_base_epilogue_actor_pair_plan_v1',
        fusion_phase='represented_operands',fusion_operation_readout=result_ref,fusion_numerical_prerequisite=None)
    value['current_root_authority_skeleton']['software_source_sha256']=source
    entry=str(HERE/(PREFIX+'worker-v1.py'));ap=str(HERE/(PREFIX+'root-admitted-plan-v1.json'))
    command=[str(ROOT/'benchmarks/.venv/bin/python'),entry,'--run','--plan',ap,'--plan-sha','<exact sealed root plan SHA>','--output','{output}']
    value['future_command']=command;value['queue_proposal'].update(label='e2b_grpo_B1_base_epilogue_actual_graph1_actor_resume_20261011_gpu0_v1',command=command)
    value['future_root_source_rehash_budget_bytes']=64*2**20
    value['source_map_inherits_unread_model_tokenizer_metadata_pins']=True
    return value

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args()
    if not args.write:print('{"default_off":true,"dispatch_allowed":false}');return
    if os.sched_getaffinity(0)!={44} or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Only assigned CPU source preparation')
    value=build();path=HERE/(PREFIX+'preparation-v1.json')
    with path.open('x') as handle:handle.write(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,default_off=True,sources=len(value['source_sha256']),read_bytes=value['source_preparation_bytes'])))

if __name__=='__main__':main()
