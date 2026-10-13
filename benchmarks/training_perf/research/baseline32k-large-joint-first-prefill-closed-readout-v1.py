"""Closed-only metadata readout; never read model or checkpoint tensor payloads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
HERE=ROOT/'benchmarks/training_perf/research'
LABEL='baseline32k-large-joint-first-prefill-v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
PINS={}


def stable(path,cap=8*2**20):
    path=Path(path);before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    signature=lambda x:[x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns]
    assert signature(before)==signature(after),str(path)
    PINS[str(path)]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat=signature(after))
    return raw


def readout():
    receipt=json.loads(stable(JOB/'receipt.json'))
    assert receipt['label']==LABEL and receipt['finished_utc'] and isinstance(receipt['exit_code'],int)
    parent=json.loads(stable(JOB/'worker/controller.json'))
    assert parent['closed'] is True and parent['owned_consumer_removed'] is True
    terminal=parent['container_state']
    assert terminal['Running'] is False and terminal['Pid']==0 and terminal['Status']=='exited'
    assert terminal['ExitCode']==parent['exit_code']==receipt['exit_code']
    queued_raw=stable(JOB/'job.json');queued=json.loads(queued_raw)
    launch=json.loads(stable(JOB/'launch.json'))
    assert launch['job_sha256']==hashlib.sha256(queued_raw).hexdigest()==parent['queue_ingress']['job_sha256']
    assert launch['source_sha256']==queued['source_sha256'] and launch['pid']==parent['queue_ingress']['actual_launch_pid']
    assert queued['gpus']==list(range(6)) and queued['timeout_seconds']==180 and queued['kind']=='diagnostic'
    assert parent['queue_ingress']['requested_lock_count']==7 and parent['queue_ingress']['all_requested_locks_held']
    admission=HERE/'baseline32k-large-joint-first-prefill-admitted-v1.json'
    ap_raw=stable(admission);ap=json.loads(ap_raw)
    assert hashlib.sha256(ap_raw).hexdigest()==parent['root_admission_sha256']==queued['source_sha256'][str(admission)]
    assert launch['uuids']==ap['GPU_UUIDs'] and launch['boot_id']==ap['boot_id']
    durable=Path(parent['durable_output'])
    assert durable.name==LABEL and durable.parent==Path(ap['durable_storage_base'])
    reference_raw=stable(durable/'reference.json');native=json.loads(reference_raw)
    assert native['closed'] is True and hashlib.sha256(reference_raw).hexdigest()==parent['reference_receipt_sha256']
    assert native['schema']=='baseline32k_large_joint_first_prefill_actual_v1'
    memory=json.loads(stable(durable/'first-prefill-memory.json'))
    assert memory['closed'] is True and memory['restored'] is True and not memory['metadata_errors']
    log=stable(JOB/'worker/consumer.log',32*2**20).decode(errors='replace')
    required=[HERE/('baseline32k-large-joint-first-prefill-'+x+'-v1.py') for x in ('binding','worker','controller')]
    required.extend(HERE/x for x in ('baseline32k-large-banded-prefill-candidate-v1.py',
        'baseline32k-large-D512-prealigned-bias-integration-v1.py',
        'baseline32k-large-prealigned-bias-router-candidate-v1.py'))
    source_pins={}
    for path in required:
        raw=stable(path);digest=hashlib.sha256(raw).hexdigest()
        assert queued['source_sha256'][str(path)]==digest
        source_pins[str(path)]=digest
    state=native['joint_first_prefill'];bias=native['prealigned_bool_bias']
    assert state['prefill_method_restored'] and state['attention_bindings_restored']
    assert native['gemma512_attention_backend']['restored'] and native['owned_D512_prealigned_bias_binding']['restored'] and bias['restored']
    assert state['entered_calls']==1 and state['local_returned_calls']==5 and state['global_returned_calls']==0
    assert state['global_rows'][0]['layer']==5 and state['global_errors']==1 and state['local_errors']==0
    assert native['passed'] is False and not state['native_entire_model_prefill_returned'] and not state['explicit_stop_issued']
    assert native['actual_global_step']==0 and native['verified_genuine_GRPO_updates']==0
    assert not native['steps'] and not native['loss_inputs'] and not native['reward_groups']
    assert 'OutOfMemoryError' in native['error'] and '4127195136 bytes' in log
    assert 'line 77, in routed' in native['traceback']
    global_call=state['global_rows'][0];shape=global_call['original_mask']['shape']
    assert shape==[2,1,31488,32511] and bias['last']['backing_bytes']==4094951424
    allocations=[dict(group=x['group'],layer=x['layer'],stage=x['stage'],
                      GPU0=next(a for a in x['allocator'] if a['device']==0)) for x in memory['events']]
    return dict(schema='baseline32k_large_joint_first_prefill_closed_readout_v1',
        created_UTC=datetime.now(timezone.utc).isoformat(),CPU_metadata_only=True,closed_evidence_joined=True,
        reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),evidence=PINS,
        source_sha256=source_pins,queue=dict(exit_code=receipt['exit_code'],reason=receipt['reason'],
            wall_seconds=receipt['wall_seconds'],finished_UTC=receipt['finished_utc'],physical_GPUs=queued['gpus'],kind=queued['kind']),
        parent=dict(closed=True,passed=parent['passed'],seconds=parent['seconds'],owned_consumer_removed=True,
            consumer_id=parent['owned_container_id'],consumer_terminal_state=terminal,
            all7_actual_reservation_FDs=True,CPU_cores=parent['actual_CPU_cores'],
            copy_before_create=parent['copied_runtime_before_create'],copy_before_start=parent['copied_runtime_before_start']),
        native=dict(closed=native['closed'],passed=native['passed'],stage=native['stage'],seconds=native['seconds'],
            actual_global_step=0,verified_genuine_updates=0,complete_generation_calls=0,complete_reward_groups=0,
            complete_learner_calls=0,optimizer_callbacks=0,native_entire_prefill_completed=False,
            generation_entered=native['generation'],joint_first_prefill=state,initial_and_partial_checkpoint_metadata=native['checkpoints']),
        first_local_failure=dict(kind='Actual native CUDA allocator OOM inside efficient D512 SDPA, after prealigned bias construction',
            layer=5,physical_GPU=0,query_KV_mask=global_call,error=native['error'],traceback_tail=native['traceback'][-2500:],
            requested_bytes=4127195136,requested_shape_UNKNOWN=True,
            request_arithmetic_correspondence=dict(B=2,Q=31488,rounded_K_hypothesis=32768,element_bytes=2,
                product=2*31488*32768*2,scope='Byte correspondence only; does not prove the internal native allocated tensor shape'),
            prealigned_bias=bias['last'],queue_memory_guard_failure=False,consumer_Docker_OOMKilled=terminal['OOMKilled']),
        allocation_frontier=allocations,restoration=dict(first_prefill_witness=True,prefill_method=True,
            local_core_and_registry=True,owned_global_binding=True,prealigned_bias_router=True),
        decision='Retain failed full-model control. Local streamed core executed five native-mask-approved forwards; native global allocation still failed. Next causal gate is already-qualified online D512 forward on the identical represented original full bool mask/K32511 layout, restricted dropout0/noGrad until backward qualification.',
        qualification=dict(local_full_model_first5_call_returns=True,whole_model_prefill_capacity=False,
            full_generation=False,genuine_GRPO_update=False,numerical_or_training_quality=False,
            comparable_speed=None,useful_MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None),
        limitations=['Five local returns do not establish all50; zero global returns do not establish all10.',
            'Original StaticCache type plus consumed K32511 does not prove occupied valid cache prefix.',
            'Allocator allocated/reserved/currentfree are distinct from NVML board caps and physical ceiling.',
            'Checkpoints are original initial/final-partial metadata only; no trained checkpoint or tensor payload read.',
            'All six reserved; published placement and allocator show unused GPU5 at this frontier, not a proven placement remedy.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:
        value=readout();output=HERE/'baseline32k-large-joint-first-prefill-closed-readout-v1.json'
        assert not output.exists();output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(closed_evidence_joined=True,prefill_passed=False,output=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest())))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
