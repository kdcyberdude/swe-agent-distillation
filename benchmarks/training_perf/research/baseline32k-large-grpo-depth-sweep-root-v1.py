"""Held paired depth-sweep preparation; root alone admits fresh all-six leases."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import signal
from types import FunctionType
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-root-v1')
learner_prior=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-root-v2')
native=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v1')
controller=__import__('baseline32k-large-grpo-depth-sweep-native-controller-v1')
worker=__import__('baseline32k-large-grpo-depth-sweep-learner-worker-v1')
learner_controller=__import__('baseline32k-large-grpo-depth-sweep-learner-controller-v1')
HERE,ROOT=prior.HERE,prior.ROOT
PREFIX='baseline32k-large-grpo-depth-sweep-'
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
NATIVE_JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-depth-sweep-v1'
require,read,ref,sha=prior.require,prior.read,prior.ref,prior.sha
def write(path,value):
    prior.write(path,value)
    return ref(path)
def fixture():
    value=copy.deepcopy(prior.fixture());value['operation']=native.operation()
    return native.check_fixture(value)
def source_paths():
    return prior.import_closure(__file__)|{HERE/(PREFIX+'CPUproof-v1.py'),PROOF}
def prepare_native():
    require(read(PROOF)['passed'] and read(PROOF)['CUDA_initialized'] is False,'Actual CPU depth-layout/return/registry/codec proof')
    value=fixture()
    if native.FIXTURE.exists():require(read(native.FIXTURE)==value,'Original immutable depth retained native fixture')
    else:write(native.FIXTURE,value)
    plan=copy.deepcopy(read(prior.native.PREP))
    plan.update(operation=native.operation(),controller=str(controller.ENTRY),fixture=str(native.FIXTURE),
        source_proof=ref(PROOF),output_disk_reserve_bytes=128*2**20,
        decision='Capture exactly one native current Q/KV/O row across all60 layers plus all1610 attendedKV in firstglobal5; original q/sampler/hidden/cache/layer0 controls required before attribution.',
        source_scope='Private eager implementation-instance wrappers, no new compiled model returns or math. Actual native cached394 row remains distinct from original full1646 learner.',
        cost='90s/all6exclusive/activeGPU5/26CPU168GiB,128MiB output plus3GiB possible sampled cache growth+8GiB headroom; paid BODY5 cache options unchanged.',
        depth_sweep_resource=dict(local_current_rows_bytes=50*3*16384,global_current_rows_bytes=10*(32768+32768+8192),
            first_global_all_KV_bytes=4*1610*1024*2,possible_inherited_learner_layer0_KV_bytes=16*2**20,
            extra_receipts_and_old_controls_not_ignored=True,output_reserve_bytes=128*2**20))
    paths=source_paths()|{native.FIXTURE,prior.native.PREP,native.ROW_CONTROL/'receipt.json',
        native.ROW_CONTROL/'worker/native-layer0-attention-seam.json',native.ROW_CONTROL/'worker/native-attention-seam-calibration.json',
        ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'}
    plan['source_sha256'].update({str(path.resolve()):sha(path) for path in paths})
    controller.validate(plan);write(native.PREP,plan)
    return dict(prepared=ref(native.PREP),root_admission_required=True,GPU_calls=0)
def calibrated_native():
    receipt=read(NATIVE_JOB/'receipt.json');calibration=read(NATIVE_JOB/'worker/native-depth-sweep-calibration.json')
    require(receipt['exit_code']==0 and not receipt['timed_out'] and calibration['complete_depth_sweep']
        and calibration['layer0_Q_O_matches_original'],'Actual natural closed all60 native capture with original layer0 repeatability')
    base=calibration['native_BODY5_q_sampler_hidden_cache_calibration']
    require(base['layer_attribution_admitted'] and all(base[key] for key in (
        'native_control_q_reproduced','actual_initial_cache_hits_match_control',
        'native_final_hidden_matches_control','native_postsoftcap_sampler_matches_control')),
        'Original native q/fullsampler/finalhidden/cache retained before any learner attribution')
    return calibration
def prepare_learner():
    calibrated_native();require(read(PROOF)['passed'],'Actual CPU all60 observer protocol/source proof')
    plan=copy.deepcopy(read(worker.prior.PREP))
    plan.update(operation=worker.operation(),worker=ref(worker.ENTRY),controller=ref(Path(learner_controller.__file__).resolve()),
        actual_learner_PREP_path=str(worker.PREP),actual_learner_AP_path=str(worker.AP),
        job_label='baseline32k-large-grpo-learner-depth-sweep-v1',
        decision='Same original1646 learner/full first wave, all60 current Q/KV/O and layer5 full attendedKV; retain unchanged original q/finalhidden controls and original q rejection.',
        cost_decision='Original70/80/90-second worker/controller/queue bounds, all6/26CPU168GiB;128MiB diagnostic output. No new model/math candidate, rollout, backward, AVG or Adam.')
    plan['command'][1]=str(Path(learner_controller.__file__).resolve())
    plan['cost']['diagnostic_output_reserve_bytes']=128*2**20
    files=source_paths()|{worker.prior.PREP,NATIVE_JOB/'receipt.json',NATIVE_JOB/'worker/native-depth-sweep.json',
        NATIVE_JOB/'worker/native-depth-sweep-calibration.json'}
    for row in read(NATIVE_JOB/'worker/native-depth-sweep.json')['rows']:
        files.update(Path(item['path']) for item in row['fields'].values())
    plan['source_sha256'].update({str(path.resolve()):sha(path) for path in files})
    plan['passive_depth_sweep']=dict(native_closed_job=str(NATIVE_JOB),native_calibration=ref(NATIVE_JOB/'worker/native-depth-sweep-calibration.json'),
        layers=list(range(60)),global_full_KV_layer=5,learner_full_tokens=1646,
        original_q_limits=[.02,.10],original_q_guard_changed=False,numerical_qualified=False)
    write(worker.PREP,plan);return dict(prepared=ref(worker.PREP),root_admission_required=True,GPU_calls=0)
native_strings={'baseline32k-large-grpo-layer0-attention-seam-native-root-review-v1.json':PREFIX+'native-root-review-v1.json',
    'baseline32k-large-grpo-native-layer0-attention-seam-v1':'baseline32k-large-grpo-native-depth-sweep-v1',
    'baseline32k-large-grpo-layer0-attention-seam-native-manifest-v1.json':PREFIX+'native-manifest-v1.json'}
native_namespace=dict(prior.native_namespace,runtime=native,controller=controller,write=write)
native_code=prior.changed(prior.original_admit_native.__code__,native_strings,{})
original_admit_native=FunctionType(native_code,native_namespace,'original_admit_native')
def require_native_disk(free):
    require(free>=3*2**30+128*2**20+8*2**30,'3GiB possible sampled cache+128MiB actual output reserve+8GiB preserved headroom')
def admit_native():
    require_native_disk(shutil.disk_usage(ROOT).free)
    return original_admit_native()
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
learner_namespace=dict(learner_prior.namespace,__import__=route_import,write=write,PREFIX=PREFIX)
learner_code=prior.changed(learner_prior.original_admit.__code__,{
    'learner-root-review-v2.json':'learner-root-review-v1.json','learner-manifest-v2.json':'learner-manifest-v1.json'},{})
original_admit_learner=FunctionType(learner_code,learner_namespace,'original_admit_learner')
def admit_learner():
    calibrated_native()
    return original_admit_learner()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',choices=('native','learner'))
    parser.add_argument('--admit',choices=('native','learner'));args=parser.parse_args()
    require(not(args.prepare and args.admit),'Separate held preparation from fresh root admission')
    if not args.prepare and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)==({45} if args.prepare else {46}),
            'Explicit root coordinator CPU/no GPU visibility');signal.alarm(60)
        result=(prepare_native() if args.prepare=='native' else prepare_learner()) if args.prepare else (
            admit_native() if args.admit=='native' else admit_learner())
        print(prior.json.dumps(result))
