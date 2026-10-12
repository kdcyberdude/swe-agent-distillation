"""Default-off CLOSED-only metadata reader; never reads model/checkpoint payloads."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
B=HERE.parents[1]/'results/training_perf'
LABEL='EXPLICIT_ARGUMENT_REQUIRED'
JOB=B/'gpu_queue/jobs'/LABEL
DURABLE=B/LABEL
OUTPUT=None
WORKER=HERE/'baseline32k-unsloth-GRPO-reference-worker-v3.py'
EXPECTED_WORKER_SHA='78e8290807589b9a52b227dfcfd3564955faed436a4b4abf7abe9b8fed393f91'


def ref(path,limit=32*2**20):
    assert path.is_file() and path.stat().st_size<=limit
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path,limit=32*2**20):
    reference=ref(path,limit);return json.loads(path.read_text()),reference


def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def distribution(values):
    values=sorted(x for x in values if finite(x))
    return dict(n=len(values),sum=sum(values),min=values[0],median=statistics.median(values),
        mean=statistics.mean(values),p95=values[math.ceil(.95*len(values))-1],max=values[-1]) if values else dict(n=0,min=None,median=None,mean=None,p95=None,max=None,sum=None)


def telemetry(path):
    """Reported NVML samples only, no bandwidth or kernel-active inference."""
    if not path.exists():return None
    assert path.stat().st_size<=64*2**20
    groups={}
    with path.open(newline='') as file:
        for row in csv.DictReader(file):
            values=groups.setdefault(row['uuid'],[])
            def number(key):
                try:return float(row[key]) if row.get(key) else None
                except (ValueError,TypeError):return None
            values.append({k:number(k) for k in ('monotonic_seconds','board_power_watts','energy_millijoules','gpu_busy_pct','memory_busy_pct','pcie_rx_nvml_kb_s','pcie_tx_nvml_kb_s')})
    summaries={}
    for uuid,rows in groups.items():
        power=distribution([x['board_power_watts'] for x in rows]);energies=[x for x in rows if finite(x['energy_millijoules'])]
        counter=None
        if len(energies)>=2 and energies[-1]['energy_millijoules']>=energies[0]['energy_millijoules']:
            counter=dict(joules=(energies[-1]['energy_millijoules']-energies[0]['energy_millijoules'])/1000,
                covered_seconds=energies[-1]['monotonic_seconds']-energies[0]['monotonic_seconds'])
        summaries[uuid]=dict(samples=len(rows),sample_span_seconds=rows[-1]['monotonic_seconds']-rows[0]['monotonic_seconds'],
            board_power_watts_sample_distribution=power,NVML_energy_counter_delta=counter,
            raw_gpu_busy_pct=distribution([x['gpu_busy_pct'] for x in rows]),
            raw_memory_busy_pct=distribution([x['memory_busy_pct'] for x in rows]),
            raw_PCIe_RX_NVML_KBps=distribution([x['pcie_rx_nvml_kb_s'] for x in rows]),
            raw_PCIe_TX_NVML_KBps=distribution([x['pcie_tx_nvml_kb_s'] for x in rows]))
    return dict(path=str(path),bytes=path.stat().st_size,nominal_sampler_wait_seconds=.2,per_GPU=summaries,
        scope='Controller sampled window including startup/heldout/training/checkpoints, not exact training boundaries. Counter delta is only first-to-last available sample. Sample means are not time-weighted exactjob averages.',
        GPUbusy_is_not_MFU=True,memorybusy_is_not_HBM_byte_bandwidth=True,
        PCIe_samples_not_qualified_P2P_wire_bytes=True,CPU_RAM_PSU_energy_unknown=True)


def interpret(inside):
    steps=inside.get('steps',[]);losses=inside.get('loss_inputs',[]);groups=inside.get('reward_groups',[])
    audited=[s for s in steps if s.get('parameter_audit_performed') is True]
    verified=0
    for step in audited:
        measured=[step.get('gradient_norm'),step.get('parameter_delta_L2')]
        actual=bool(step.get('actual_nonzero_GRPO_signal') and step.get('finite_gradients') and step.get('finite_parameters')
            and all(finite(x) and x>0 for x in measured) and (step.get('changed_parameter_coordinates') or 0)>0)
        assert step.get('genuine_effective_update')==actual
        verified+=int(actual)
    assert verified==inside.get('verified_genuine_GRPO_updates',0)
    reward_curve=[]
    for index,group in enumerate(groups):
        components=group.get('components',{});total=group.get('total_rewards')
        if set(components)=={'function_works','no_cheating','correctness_check','speed_check'} and all(len(x)==2 and all(finite(v) for v in x) for x in components.values()):
            expected=[sum(x[i] for x in components.values()) for i in range(2)]
            assert expected==total and group.get('population_std')==abs(expected[0]-expected[1])/2
        reward_curve.append(dict(group_index=index,completion_sha256=group.get('completion_sha256'),components=components,
            total_rewards=total,population_std=group.get('population_std'),coverage_known=group.get('coverage_known'),closed_UTC=group.get('closed_UTC')))
    phases={}
    for key,timekey in [('steps','wall_seconds'),('generation','host_call_seconds'),('rollouts','host_call_seconds'),('training_calls','host_call_seconds'),('loss_inputs','host_call_seconds'),('rewards','seconds')]:
        phases[key]=distribution([row.get(timekey) for row in inside.get(key,[])])
    phase_contract='Nested host-call and step wall intervals; sums across phases are not a partition. Generation includes host scheduling; compute_loss may internally backward. No CUDA-active or hardware-bandwidth claim.'
    logs=inside.get('trainer_log_history',[]);curves=[];GA=inside.get('effective_GRPOConfig_after_trainer',{}).get('gradient_accumulation_steps')
    for index,step in enumerate(steps):
        row=dict(step=step.get('step'),started_UTC=step.get('started_UTC'),closed_UTC=step.get('closed_UTC'),
            wall_seconds=step.get('wall_seconds'),learning_rates=step.get('learning_rates'),parameter_audit_performed=step.get('parameter_audit_performed'),
            genuine_effective_update=step.get('genuine_effective_update'),gradient_norm=step.get('gradient_norm'),parameter_delta_L2=step.get('parameter_delta_L2'),
            trainer_logs=[log for log in logs if log.get('step')==step.get('step')])
        if isinstance(GA,int) and len(losses)==len(steps)*GA:
            batch=losses[index*GA:(index+1)*GA];row.update(active_completion_tokens=sum(x.get('active_completion_tokens') or 0 for x in batch),
                prompt_tokens=sum(x.get('prompt_tokens') or 0 for x in batch),reward_group_indices=sorted({x['current_reward_group_index'] for x in batch if isinstance(x.get('current_reward_group_index'),int)}))
        else:row.update(active_completion_tokens=None,prompt_tokens=None,reward_group_indices=None)
        curves.append(row)
    probes=inside.get('heldout',[]);fixed=None
    if len(probes)==2:
        first,last=probes
        a=[(x.get('seed'),x.get('n'),x.get('A_sha256'),x.get('B_sha256')) for x in first.get('matrices',[])]
        b=[(x.get('seed'),x.get('n'),x.get('A_sha256'),x.get('B_sha256')) for x in last.get('matrices',[])]
        fixed=bool(len(a)==len(b)==2 and all(x[2] and x[3] for x in a) and a==b)
    globalsteps=inside.get('actual_global_step');time=inside.get('training_wall_seconds')
    return dict(actual_global_steps=globalsteps,actual_optimizer_callback_rows=len(steps),audited_parameter_update_steps=[x.get('step') for x in audited],
        verified_genuine_effective_updates=verified,known_false_audited_updates=sum(x.get('genuine_effective_update') is False for x in steps),
        unknown_parameter_update_coverage=sum(x.get('genuine_effective_update') is None for x in steps),
        configured_max_steps=inside.get('effective_GRPOConfig_after_trainer',{}).get('max_steps'),
        actual100_steps_complete=bool(globalsteps==100 and len(steps)==100 and inside.get('stage')=='complete' and inside.get('closed')),
        actual_training_wall_seconds=time,whole_worker_seconds=inside.get('seconds'),
        actual_optimizer_calls_per_training_wall_second=globalsteps/time if finite(globalsteps) and finite(time) and time>0 else None,
        learner_active_completion_tokens=inside.get('useful_active_completion_tokens'),learner_prompt_tokens=inside.get('actual_prompt_tokens'),
        token_warning='Learner mask sums across actual loss microbatches; generation output_slots include padding/EOS. They are separate units. No configured100-step throughput extrapolation.',
        phase_host_seconds=phases,phase_scope=phase_contract,step_learning_curve=curves,reward_learning_curve=reward_curve,
        raw_trainer_metrics=inside.get('trainer_metrics'),actual_effective_args=inside.get('effective_GRPOConfig_after_trainer'),
        configured_combined_context=inside.get('default_max_context'),maximum_prompt_length=inside.get('maximum_prompt_length'),
        dense32768_context_result=False,actual_context_length_histogram=None,
        heldout=probes,heldout_matrix_values_joined_equal=fixed,
        heldout_scope='Two small fixed unseen matrix instances for the same task prompt; greedy bounded pre/post. Not heldoutprompts, multiple seeds or broad convergence.',
        max_Torch_allocated_bytes=inside.get('max_Torch_allocated_bytes'),max_Torch_reserved_bytes=inside.get('max_Torch_reserved_bytes'),
        memory_scope='Peak across model/heldout/training/checkpoint lifecycle, not proof of sustained utilization',
        numerical_qualification=False,pilot_training_quality_qualification=False,broader_convergence_qualification=False,
        useful_MFU=None,HBM_byte_bandwidth=None,qualified_PCIe_P2P_bandwidth=None,comparable_speedup=None,
        native_actor_learner_q_qualification=False,stock_regular_generation_scope='StockTRLG2/BNPO/KL.001 matrix workload, not canonicalSWE actual-q K6; separate objectives.')


def main(job_path,durable_path,output_path):
    global JOB,DURABLE,OUTPUT,LABEL
    JOB=job_path.resolve();DURABLE=durable_path.resolve();OUTPUT=output_path.resolve();LABEL=JOB.name
    assert JOB.parent==(B/'gpu_queue/jobs').resolve() and LABEL.startswith('baseline32k-unsloth-GRPO-reference-')
    assert DURABLE.parent==B.resolve() and DURABLE.name==LABEL
    assert OUTPUT.parent==HERE.resolve() and OUTPUT.name.startswith('baseline32k-unsloth-GRPO-reference-readout-') and OUTPUT.suffix=='.json'
    assert os.sched_getaffinity(0)=={44} and not OUTPUT.exists()
    queue,qref=read(JOB/'receipt.json',2**20)
    assert queue['label']==LABEL and queue.get('finished_utc'), 'No natural CLOSED queue evidence yet'
    controller_path=JOB/'worker/controller.json'
    controller,cref=read(controller_path,4*2**20) if controller_path.exists() else ({},None)
    if not controller.get('finished_UTC'):
        unknown=dict(schema='baseline32k_unsloth_GRPO_reference_closed_readout_v4',queue=qref,controller=cref,reader=ref(Path(__file__).resolve()),
            closed_UTC=queue['finished_utc'],passed=False,qualification='Queue CLOSED but terminalcontroller evidence missing; actorcleanup and learning result unknown',
            queue_exit_code=queue.get('exit_code'),queue_reason=queue.get('reason'),actual_training_result=None,owned_consumer_removed=None,
            durable_output_metadata_not_opened=True,tensor_model_checkpoint_payloads_read=0,framework_GPU_Docker_calls=0)
        OUTPUT.write_text(json.dumps(unknown,indent=2)+'\n')
        print(json.dumps(dict(passed=False,output=ref(OUTPUT))));return
    job,jref=read(JOB/'job.json',2**20);launch,lref=read(JOB/'launch.json',2**20)
    assert job['label']==LABEL and launch['job_sha256']==jref['sha256']
    assert launch['source_sha256']==job['source_sha256'] and job['source_sha256'][str(WORKER)]==EXPECTED_WORKER_SHA
    assert ref(WORKER)['sha256']==EXPECTED_WORKER_SHA
    result=dict(schema='baseline32k_unsloth_GRPO_reference_closed_readout_v4',created_UTC=datetime.now(timezone.utc).isoformat(),
        queue=qref,controller=cref,job=jref,launch=lref,reader=ref(Path(__file__).resolve()),worker=ref(WORKER),
        closed_UTC=queue['finished_utc'],queue_reason=queue.get('reason'),queue_exit_code=queue.get('exit_code'),
        whole_queue_seconds=queue.get('wall_seconds'),whole_controller_seconds=controller.get('seconds'),
        all7_ingress_locks_verified=controller.get('queue_ingress',{}).get('all7_locks_held'),
        owned_consumer_removed=controller.get('owned_consumer_removed'),cleanup_error=controller.get('cleanup_error'),
        controller_error=controller.get('error'),passed=False,qualification='CLOSED failed/unknown result until actual reference metadata is joined',
        actual_training_result=None,checkpoints=[],tensor_model_checkpoint_payloads_read=0,framework_GPU_Docker_calls=0,
        allocated_compute_GPU_indices=[2],comparison_reserved_GPU_indices=list(range(6)),GPU6_excluded=True)
    path=DURABLE/'reference.json'
    if path.exists():
        inside,iref=read(path)
        if controller.get('reference_receipt_sha256'):assert iref['sha256']==controller['reference_receipt_sha256']
        result['actual_reference_receipt']=iref;result['actual_training_result']=interpret(inside)
        for checkpoint in inside.get('checkpoints',[]):
            files=[]
            for row in checkpoint.get('files',[]):
                local=DURABLE/row['path'];local.resolve().relative_to(DURABLE.resolve())
                assert local.is_file() and not local.is_symlink();actualbytes=local.stat().st_size
                files.append(dict(path=str(local),recorded_sha256=row.get('sha256'),recorded_bytes=row.get('bytes'),
                    actual_stat_bytes=actualbytes,stat_matches_record=actualbytes==row.get('bytes'),payload_hash_independently_rechecked=False))
            result['checkpoints'].append(dict(label=checkpoint.get('label'),step=checkpoint.get('global_step'),files=files,
                actual_serialized_bytes=sum(x['actual_stat_bytes'] for x in files),adapter_tensor_bytes=checkpoint.get('adapter_tensor_bytes'),
                optimizer_rng_tensor_bytes=checkpoint.get('optimizer_rng_tensor_bytes'),initial_full_adapter_present=checkpoint.get('initial_full_adapter_present')))
        result['passed']=bool(queue.get('exit_code')==0 and controller.get('passed') and controller.get('owned_consumer_removed') and not controller.get('cleanup_error') and inside.get('closed') and inside.get('passed'))
        result['qualification']='Actual stock reference completed; functional/audited updates only, no broadconvergence/numerical/32K claim' if result['passed'] else 'Retained CLOSED partial/failed stock reference; no promoted speed or quality result'
    else:
        log=JOB/'worker/consumer.log';tail=''
        if log.exists():
            assert log.stat().st_size<=64*2**20
            with log.open('rb') as file:file.seek(max(0,log.stat().st_size-16384));tail=file.read().decode(errors='replace')
        result.update(actual_reference_receipt=None,consumer_log=ref(log,64*2**20) if log.exists() else None,terminal_worker_traceback=tail[tail.rfind('Traceback (most recent call last):'):] if 'Traceback (most recent call last):' in tail else None,
            observed_training_global_steps=None,throughput=None,useful_MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,quality_or_convergence_qualified=False)
        if "Permission denied: '/output/reference.tmp'" in tail:
            directories=[]
            for directory in (DURABLE,DURABLE/'work'):
                st=directory.stat();directories.append(dict(path=str(directory),UID=st.st_uid,GID=st.st_gid,mode=oct(st.st_mode&0o7777)))
            users=[]
            for call in controller.get('calls',[]):
                if call.get('argv',[])[:2]==['docker','inspect']:
                    try:
                        for item in json.loads(call['stdout']):
                            if item.get('Id')==controller.get('owned_container_id'):users.append(dict(User=item.get('Config',{}).get('User'),CapDrop=item.get('HostConfig',{}).get('CapDrop')))
                    except (ValueError,KeyError):pass
            result['qualification']='CLOSED output-permission startup failure; no training receipt or qualified baseline'
            result['failure_cause']=dict(observed_terminal='PermissionError writing /output/reference.tmp in finally publish()',
                secondary_controller='Missing reference.json after worker failed to publish',
                original_caught_try_error='unknown; stored only in-memory, lost when finally publish failed',
                inferred_first_site='/output/work/model creation: first try operation and model view absent; exact originalexception not retained',
                inference_not_direct_exception_evidence=True,model_view_present=(DURABLE/'work/model').exists(),
                host_directory_stats=directories,retained_consumer_user_and_capdrop=users,
                permissions_explanation='Default root with CapDrop ALL does not have DAC override; hostUID1000 directories0775 grant others no write. Currentstat plus retained containerconfig support the mismatch.',
                no_model_or_learner_result='No reference metadata; no training speedup/quality/MFU claimed.')
    result['board_telemetry']=telemetry(JOB/'worker/telemetry.csv')
    result['limits']=['OnlyGPU2 computes; reserving0-5 isolates comparison but is not sixGPUdistributedtraining.',
        'Missing evidence remains unknown. Closed startupfailure is dispatched work that failed, not no work dispatched or a hardwarelimit.',
        'Originalspeed reward uses host timings; changing evaluator/CPU allocation would change the reference.',
        'Standard serialized checkpoint filebytes are distinct from tensorpayload estimates. Payloads were not opened by reader.']
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=result['passed'],qualification=result['qualification'],output=ref(OUTPUT))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',action='store_true')
    parser.add_argument('--job',type=Path);parser.add_argument('--durable',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.closed:
        if args.job is None or args.durable is None or args.output is None:parser.error('--closed requires explicit --job --durable --output')
        main(args.job,args.durable,args.output)
    else:print('{"default_off":true,"framework_GPU_Docker_payload_calls":0,"running_outputs_read":false}')
