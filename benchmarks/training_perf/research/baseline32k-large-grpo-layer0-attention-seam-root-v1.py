"""Prepare paired retained attention witnesses; fresh admission is root-only."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
from types import CodeType,FunctionType
native=__import__('baseline32k-large-grpo-layer0-attention-seam-native-runtime-v1')
controller=__import__('baseline32k-large-grpo-layer0-attention-seam-native-controller-v1')
worker=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-worker-v1')
learner_controller=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-controller-v1')
native_root=__import__('baseline32k-large-grpo-native-KV-root-v1')
learner_root=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v14')
HERE,ROOT=native.HERE,native.ROOT
PREFIX='baseline32k-large-grpo-layer0-attention-seam-'
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
NATIVE_JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-layer0-attention-seam-v1'
read,write,sha,require=native.read,native.write,native.sha,native.require
def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def fixture():
    value=copy.deepcopy(native_root.fixture());value['operation']=native.operation()
    return native.check_fixture(value)
def import_closure(entry):
    pending=[Path(entry).resolve()];result=set()
    while pending:
        path=pending.pop()
        if path in result:continue
        result.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__' and node.args:
                name=node.args[0]
                if isinstance(name,ast.Constant) and isinstance(name.value,str):
                    target=HERE/(name.value+'.py')
                    if target.is_file():pending.append(target)
    return result
def sources():
    paths=import_closure(__file__)|{HERE/(PREFIX+'CPUproof-v1.py'),PROOF}
    return {str(path):sha(path) for path in sorted(paths)}
def prepare_native():
    require(read(PROOF)['passed'] and read(PROOF)['CUDA_initialized'] is False,'Closed CPU layout/delegation/codec proof')
    value=fixture()
    if native.FIXTURE.exists():require(read(native.FIXTURE)==value,'Exact retained native fixture')
    else:write(native.FIXTURE,value)
    plan=copy.deepcopy(read(native.prior.PREP))
    plan.update(operation=native.operation(),controller=str(controller.ENTRY),fixture=str(native.FIXTURE),
        timeout_seconds=90,source_proof=ref(PROOF),output_disk_reserve_bytes=64*2**20,
        additional_live_GPU_tensor_bytes_at_most=64*2**20,
        decision='Retain native post-RoPE Q, actual1024 K/V cache keys and attention output for position1609; unchanged BODY5 q/sampler/hidden/cache calibration before attribution.',
        source_scope='Private post-compilation eager implementation-instance wrapper delegates once; no compiled output or model/kernel arithmetic change.',
        cost='90s/all6exclusive/activeGPU5; same earned BODY5 cache plus≤64MiB output. Passive copies alter diagnostic time; no performance comparison.',
        passive_attention_seam=dict(mathematical_D=256,physical_cache_last_dim=512,
            attended_key_positions=[586,1610],logical_pages=list(range(36,101)),
            padding_or_masked_future_values_copied=0,requires_exact_control_calibration=True))
    plan['source_sha256'].update(sources())
    plan['source_sha256'][str(native.FIXTURE)]=sha(native.FIXTURE)
    plan['source_sha256'][str(native.prior.PREP)]=sha(native.prior.PREP)
    controller.validate(plan);write(native.PREP,plan)
    return dict(prepared=ref(native.PREP),root_admission_required=True,GPU_calls=0)
def calibrated_native():
    receipt=read(NATIVE_JOB/'receipt.json');calibration=read(NATIVE_JOB/'worker/native-attention-seam-calibration.json')
    require(receipt['exit_code']==0 and not receipt['timed_out'] and calibration['complete_passive_seam']
        and calibration['current_KV_matches_original_witness'],'Actual closed complete native seam prerequisite')
    base=calibration['native_BODY5_q_sampler_hidden_cache_calibration']
    require(base['layer_attribution_admitted'] and all(base[name] for name in (
        'native_control_q_reproduced','actual_initial_cache_hits_match_control',
        'native_final_hidden_matches_control','native_postsoftcap_sampler_matches_control')),
        'Native original q/fullsampler/finalhidden/cache calibration, no observer-induced attribution')
    return calibration
def prepare_learner():
    calibrated_native()
    require(read(PROOF)['passed'],'Actual CPU geometry/control/restore proof')
    plan=copy.deepcopy(read(worker.prior.PREP))
    plan.update(operation=worker.operation(),job_label='baseline32k-large-grpo-learner-layer0-attention-seam-v1',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'learner-controller-v1.py')),
            '--run','--output','{output}'],timeout_seconds=90,
        decision='Retain original full1646 learner Q/1024 K/V/output row1609 inside actual resident v8; preserve six original q/finalhidden controls and original rejection before native comparison.',
        cost_decision='90s all6/26CPU/168GiB original guarded resource allocation. Earned13 completed33.16s; additional16MiB witness copy. NoBackward/AVG/Adam/newrollouts/performance/MFU qualification.')
    plan['cost'].update(worker_seconds=70,controller_seconds=80,queue_seconds=90,
        diagnostic_output_reserve_bytes=64*2**20)
    plan['source_sha256'].update(sources())
    plan['source_sha256'][str(worker.prior.PREP)]=sha(worker.prior.PREP)
    files=[NATIVE_JOB/'receipt.json',NATIVE_JOB/'worker/native-attention-seam-calibration.json',
        NATIVE_JOB/'worker/native-layer0-attention-seam.json']
    fields=read(files[-1])['observations'][0]['fields']
    files += [Path(item['path']) for item in fields.values()]
    plan['source_sha256'].update({str(path):sha(path) for path in files})
    plan['passive_paired_attention_seam']=dict(native_closed_job=str(NATIVE_JOB),native_calibration=ref(files[1]),
        mathematical_D=256,full_original_learner_tokens=1646,attended_key_positions=[586,1610],
        learner_q_mean_limit=.02,learner_q_max_limit=.10,original_C_norms=True,
        attribution_requires_both_original_controls=True,padding_or_masked_future_values_copied=0)
    write(worker.PREP,plan)
    return dict(prepared=ref(worker.PREP),root_admission_required=True,GPU_calls=0)
def changed(code,strings,integers):
    def part(value):
        if isinstance(value,CodeType):return changed(value,strings,integers)
        if isinstance(value,tuple):return tuple(part(item) for item in value)
        if isinstance(value,str):return strings.get(value,value)
        if type(value) is int:return integers.get(value,value)
        return value
    return code.replace(co_consts=tuple(part(value) for value in code.co_consts))
native_namespace=dict(native_root.native_admit.__globals__,runtime=native,controller=controller)
native_code=changed(native_root.native_admit.__code__,{
    'baseline32k-large-grpo-native-KV-root-review-v1.json':PREFIX+'native-root-review-v1.json',
    'baseline32k-large-grpo-native-layer0-KV-correspondence-v1':'baseline32k-large-grpo-native-layer0-attention-seam-v1',
    'baseline32k-large-grpo-native-KV-manifest-v1.json':PREFIX+'native-manifest-v1.json'},{300:90})
original_admit_native=FunctionType(native_code,native_namespace,'original_admit_native',native_root.native_admit.__defaults__)
def require_native_disk(free):
    require(free>=3*2**30+64*2**20+8*2**30,
        '3GiB possible sampled cache growth+64MiB retained output+8GiB preserved headroom')
def admit_native():
    require_native_disk(shutil.disk_usage(ROOT).free)
    return original_admit_native()
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
learner_namespace=dict(learner_root.namespace,__import__=route_import,read=read,write=write)
learner_code=changed(learner_root.original_admit.__code__,{
    'root-review-v14.json':PREFIX+'learner-root-review-v1.json',
    'manifest-v14.json':PREFIX+'learner-manifest-v1.json'},{900:90,300:90,280:80,240:70})
# Existing root uses PREFIX + leaf; bind the new prefix and bare leaves.
learner_code=changed(learner_code,{PREFIX+'learner-root-review-v1.json':'learner-root-review-v1.json',
    PREFIX+'learner-manifest-v1.json':'learner-manifest-v1.json'},{})
learner_namespace['PREFIX']=PREFIX
original_admit_learner=FunctionType(learner_code,learner_namespace,'original_admit_learner')
def admit_learner():
    calibrated_native()
    return original_admit_learner()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',choices=('native','learner'));parser.add_argument('--admit',choices=('native','learner'))
    args=parser.parse_args();require(not(args.prepare and args.admit),'Separate held preparation and fresh root admission')
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),
            'Explicit coordinator CPU and no GPU visibility');signal.alarm(60)
        result=(prepare_native() if args.prepare=='native' else prepare_learner()) if args.prepare else (
            admit_native() if args.admit=='native' else admit_learner())
        print(json.dumps(result))
