"""Closed metadata-only large10 failure readout; never opens model/adapter/optimizer tensors."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import resource
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-large-GRPO32K-sharded-v10';JOB=B/'gpu_queue/jobs'/LABEL;DURABLE=B/LABEL
OUT=H/'baseline32k-unsloth-large-parallel-readout-v10.json'


def read(path,cap=2**20):
    before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def select(row,keys):return {key:row.get(key) for key in keys}


def main():
    began=time.monotonic();assert not OUT.exists()
    raw,queue_ref=read(JOB/'receipt.json');queue=json.loads(raw)
    raw,parent_ref=read(JOB/'worker/controller.json');parent=json.loads(raw)
    raw,worker_ref=read(DURABLE/'reference.json',4*2**20);worker=json.loads(raw)
    raw,job_ref=read(JOB/'job.json');job=json.loads(raw)
    raw,launch_ref=read(JOB/'launch.json');launch=json.loads(raw)
    assert queue['reason']=='completed' and queue['exit_code']==1 and not queue['timed_out']
    assert parent['reference_receipt_sha256']==worker_ref['sha256'] and parent['owned_consumer_removed'] is True
    assert worker['closed'] is True and worker['passed'] is False and worker['stage']=='trainer'
    assert worker['actual_global_step']==worker['verified_genuine_GRPO_updates']==len(worker['steps'])==0
    assert worker['error']=="FileNotFoundError: [Errno 2] No such file or directory: '/input/head-operation-reference.json'"
    assert launch['job_sha256']==parent['queue_ingress']['job_sha256']==job_ref['sha256']
    assert launch['pid']==parent['queue_ingress']['actual_launch_pid'] and launch['source_sha256']==job['source_sha256']
    wp=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v8.py';source=read(wp)[1]
    assert source['sha256']=='518609c9b440f8b71a971e8ee74792c3da01d8d5ff6ba581b26d91048863e186'
    assert job['source_sha256'][str(wp)]==source['sha256']
    prep_path=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v8.json'
    raw,prep_ref=read(prep_path);prep=json.loads(raw)
    creates=[row['argv'] for row in parent['calls'] if row.get('argv',[])[:2]==['docker','create']]
    assert len(creates)==1
    mounts=[creates[0][index+1] for index,value in enumerate(creates[0][:-1]) if value=='--mount']
    parsed=[]
    for text in mounts:
        values={};flags=[]
        for part in text.split(','):
            if '=' in part:key,value=part.split('=',1);values[key]=value
            else:flags.append(part)
        parsed.append(dict(**values,flags=flags))
    expected=prep['head_operation_input_mounts']
    assert {row['inside_path'] for row in expected}=={'/input/head-operation-reference.json','/input/head-operation-readout.json','/input/head-operation-worker.py'}
    missing=[row for row in expected if not any(x.get('target')==row['inside_path'] for x in parsed)]
    assert len(missing)==3
    guards=worker.get('computational_guard_scopes');boundaries=worker.get('functional_boundary_guard')
    assert guards is None and boundaries is None
    roles=('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs')
    stopped=worker.get('native_stop_contract',{});preflight=worker.get('native_stop_binding_preflight',[])
    assert len(preflight)==3 and all(row['all_equal'] for row in preflight)
    assert stopped['native_stop_ids']==[1,106,50] and stopped['native_PAD']==0 and stopped['calls']==[]
    checkpoints=[]
    for row in worker['checkpoints']:
        files=[]
        for item in row['files']:
            rel=Path(item['path']);assert not rel.is_absolute() and '..' not in rel.parts
            path=DURABLE/rel;exists=path.is_file();size=path.stat().st_size if exists else None
            assert exists and size==item['bytes']
            files.append(dict(path=str(path),recorded_sha256=item['sha256'],bytes=size,stat_matches_record=True,payload_hash_rechecked=False))
        checkpoints.append(dict(**select(row,('label','global_step','adapter_tensor_bytes','optimizer_rng_tensor_bytes','initial_full_adapter_present','seconds')),files=files))
    assert len(checkpoints)==1 and checkpoints[0]['label']=='final-partial' and checkpoints[0]['global_step']==0
    placements=[dict(**select(row,('label','actual_parameter_CUDA_indices','actual_hf_device_map_present','tied_embedding_head')),
        parameter_device_counts={device:sum(item['device']==device for item in row['parameters']) for device in sorted({item['device'] for item in row['parameters']})})
        for row in worker['placement_audits']]
    record=dict(schema='baseline32k_unsloth_large_parallel_closed_readout_v10',created_UTC=datetime.now(timezone.utc).isoformat(),passed_readout=True,
        evidence=[queue_ref,parent_ref,worker_ref,job_ref,launch_ref,source,prep_ref,read(H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v10.py')[1],read(Path(__file__).resolve())[1]],
        actual_outcome=dict(label=LABEL,queue_exit_code=1,consumer_exit_code=parent.get('exit_code'),closed=True,passed=False,stage='trainer',
            error=worker['error'],worker_seconds=worker['seconds'],parent_seconds=parent['seconds'],queue_seconds=queue['wall_seconds'],
            actual_global_step=0,optimizer_callbacks=0,verified_genuine_GRPO_updates=0,actual_CPU_ids=parent['actual_CPU_cores'],
            owned_consumer_removed=True,cleanup_error=parent.get('cleanup_error'),OOMKilled=parent.get('container_state',{}).get('OOMKilled')),
        first_causal_failure=dict(kind='REQUIRED_READONLY_INPUT_MOUNTS_OMITTED',
            required_file='/input/head-operation-reference.json',other_required_OP2_inputs_also_missing=True,
            missing_declared_inputs=missing,actual_recorded_Docker_mounts=parsed,
            frontier='Native packedload/LoRA/threeCUDA placement and nativeSTOPmethod binding passed; head_operation_basis attempted its firstfile before head/scopedfunctional guards and training.'),
        actual_runtime_placement=placements,actual_packed_audits=[select(row,('label','packed_module_count')) for row in worker.get('packed_audits',[])],
        native_STOP_gates=dict(fullmodule_signature_preflight_all_three_passed=True,native_stop_ids=[1,106,50],native_PAD=0,
            original_scalar_trainer_EOS=stopped['original_scalar_trainer_EOS'],returned_generation_or_stop_membership_tested=False),
        computational_guard=dict(binding_reached=False,owner_forward_calls=None,CUDA_role_counts={label:0 for label in roles},
            CUDA_role_success=None,strict_CPU_rejection_tested=False,first_rejected_saved_tensor_metadata=worker.get('rejected_saved_tensor_metadata')),
        learning=dict(reward_groups=len(worker['reward_groups']),loss_microbatches=len(worker['loss_inputs']),genuine_update=False,
            actual_parameter_delta=None,actual_optimizer_state_before_update=None,NaN_check_coverage='No learner/functional computation reached; absenceofNaN record isnotfinite-gradient proof.'),
        actual_occupancy=dict(configured_combined_context_cap=32768,generation_calls=len(worker['generation']),returned_prompt_completion_rows=[],
            actual_model_sequence_shapes=[],scope='No fullmodelforward or generation occupancy earned;32768cap is configuration only, not32Kfit orworkload.'),
        checkpoint_metadata=checkpoints,checkpoint_budget_scope='Only actualfinal-partial step0 adapter and5104B optimizer/RNG tensorpayload were retained. Initial hash/RNG checkpoint wasnotreached. Workerdesigninitial checkpoint recordsmetadata/hashes withoutafulladaptercopy; no invented doubledinitialweights budget.',
        next_causal_decision=dict(worker_math_or_guard_change_needed=False,
            minimal_fix='Append-only rootparent includes allthree exact PREP.head_operation_input_mounts readonly alongsidefunctionalbasis. Preserveworker8/source/math/strictCUDAguard/STOPs.',
            prelaunch_check='Execute actual Dockerargv construction with CPUstubs and compareevery declared requiredinsidepath/source/readonly flag, includingfunctionalbasis. Missing/alteredsource/RWnegative cases mustreject beforeDocker/modelload.',
            profile_gate='Genuine completefunctional2callbacks/positiveLRgradient+parameterdelta mustbeearned before sustained600s/perminute baseline/profile qualification. No blindmodelretry before mountproof.'),
        qualification=dict(functional=False,numerical_pipeline=False,training_quality=False,convergence=False,full_context_32K_fit=False,sustained600s=False,
            concurrent_comparable_speed=False,MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,board_energy=None),
        independent_execution=dict(CPU=45,max_RAM_GiB=2,framework_GPU_Docker_AP_queue_Git_network_tensor_model_DSO_calls=0,
            metadata_only=True,checkpoint_tensors_not_opened=True,seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    raw=json.dumps(record,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=64*2**10
    with OUT.open('x') as stream:stream.write(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),functional=False,first_failure='Missing declared OP2readonly mounts')))


if __name__=='__main__':main()
