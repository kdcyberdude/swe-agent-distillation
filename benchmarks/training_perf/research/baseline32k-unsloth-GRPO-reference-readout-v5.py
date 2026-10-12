"""Default-off CLOSED-only metadata reader; never reads model/checkpoint payloads."""
import argparse
import ast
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
EXPECTED_WORKER_SHA='9efefab6411db63d63b725d33e605e901718619c352b6fcdfbc0316582eeb81b'
EXPECTED_PARENT_SHA='5101cda5d007b1c7c9f4fb893ce028408cbf51432267aa542bd951b58100ec61'
EXPECTED_INSIDE_SCHEMA='baseline32k_unsloth_GRPO_reference_actual_v4'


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
            and all(finite(x) and x>0 for x in measured) and (step.get('changed_parameter_coordinates') or 0)>0
            and any(finite(x) and x>0 for x in step.get('learning_rates',[])))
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
        actual100_steps_complete=bool(globalsteps==100 and [x.get('step') for x in steps]==list(range(1,101)) and inside.get('stage')=='complete' and inside.get('closed') and inside.get('passed') and all(finite(x.get('wall_seconds')) for x in steps)),
        actual_callback_numbers_contiguous=[x.get('step') for x in steps]==list(range(1,len(steps)+1)),
        last_retained_completed_callback_step=max([x.get('step') for x in steps if isinstance(x.get('step'),int) and finite(x.get('wall_seconds'))],default=None),
        last_retained_optimizer_callback_step=max([x.get('step') for x in steps if isinstance(x.get('step'),int)],default=None),
        worker_result_closed=inside.get('closed'),worker_result_passed=inside.get('passed'),worker_result_stage=inside.get('stage'),worker_error=inside.get('error'),
        actual_model_trainable_parameters=inside.get('trainable_parameters'),actual_model_trainable_tensor_count=inside.get('trainable_tensor_count'),actual_model_trainable_bytes=inside.get('trainable_bytes'),
        actual_training_wall_seconds=time,whole_worker_seconds=inside.get('seconds'),
        actual_completed_global_steps_per_training_wall_second=globalsteps/time if finite(globalsteps) and finite(time) and time>0 and inside.get('closed') else None,
        actual_recorded_optimizer_callbacks_per_training_wall_second=len(steps)/time if finite(time) and time>0 and inside.get('closed') else None,
        actual_optimizer_calls_per_training_wall_second=inside['actual_optimizer_calls']/time if finite(inside.get('actual_optimizer_calls')) and inside.get('actual_optimizer_calls')==len(steps) and finite(time) and time>0 and inside.get('closed') else None,
        learner_active_completion_tokens=inside.get('useful_active_completion_tokens'),learner_prompt_tokens=inside.get('actual_prompt_tokens'),
        token_warning='Learner mask sums across actual loss microbatches; generation output_slots include padding/EOS. They are separate units. No configured100-step throughput extrapolation.',
        phase_host_seconds=phases,phase_scope=phase_contract,step_learning_curve=curves,reward_learning_curve=reward_curve,
        step_wall_sum_excludes_boundary_checkpoint_seconds=phases['steps']['sum'],
        periodic_checkpoint_writer_and_fsync_seconds=sum(x['seconds'] for x in inside.get('checkpoints',[]) if x.get('label') in ('step-20','step-40','step-60','step-80') and finite(x.get('seconds'))),
        periodic_checkpoint_fsync_seconds_nested=sum(x['fsync_seconds'] for x in inside.get('checkpoints',[]) if x.get('label') in ('step-20','step-40','step-60','step-80') and finite(x.get('fsync_seconds'))),
        checkpoint_timing_scope='Step wall recorded before boundary checkpoint. Whole trainer.train wall includes step-20/40/60/80 writer+fsync. Fsync is inside checkpoint.seconds and must not be added again. Initial/final/partial saves have separate lifecycle scopes.',
        raw_trainer_metrics=inside.get('trainer_metrics'),actual_effective_args=inside.get('effective_GRPOConfig_after_trainer'),
        configured_combined_context=inside.get('default_max_context'),maximum_prompt_length=inside.get('maximum_prompt_length'),
        dense32768_context_result=False,actual_context_length_histogram=None,
        heldout=probes,heldout_matrix_values_joined_equal=fixed,
        heldout_scope='Two small fixed unseen matrix instances for the same task prompt; greedy bounded pre/post. Not heldoutprompts, multiple seeds or broad convergence.',
        max_Torch_allocated_bytes=inside.get('max_Torch_allocated_bytes'),max_Torch_reserved_bytes=inside.get('max_Torch_reserved_bytes'),
        memory_scope='Peak across model/heldout/training/checkpoint lifecycle, not proof of sustained utilization',
        numerical_qualification=False,pilot_training_quality_qualification=False,broader_convergence_qualification=False,
        useful_MFU=None,HBM_byte_bandwidth=None,qualified_PCIe_P2P_bandwidth=None,comparable_speedup=None,
        runtime_identity=inside.get('runtime_identity',inside.get('runtime_gate')),checkpoint_durability_contract=inside.get('checkpoint_durability_contract'),
        exact_common_window_board_energy=None,energy_to_equivalent_quality=None,time_to_equivalent_quality=None,
        native_actor_learner_q_qualification=False,stock_regular_generation_scope='StockTRLG2/BNPO/KL.001 matrix workload, not canonicalSWE actual-q K6; separate objectives.')


def checkpoint_metadata(durable,inside):
    """Stat emitted checkpoint paths only; never open .pt or safetensors payloads."""
    rows=[]
    for checkpoint in inside.get('checkpoints',[]):
        files=[]
        for item in checkpoint.get('files',[]):
            relative=Path(item['path']);assert not relative.is_absolute() and '..' not in relative.parts
            local=durable/relative;local.resolve().relative_to(durable.resolve())
            if local.is_symlink():raise AssertionError('Checkpoint symlink is not a retained standard payload')
            exists=local.is_file();size=local.stat().st_size if exists else None
            files.append(dict(path=str(local),recorded_sha256=item.get('sha256'),recorded_bytes=item.get('bytes'),
                actual_stat_bytes=size,file_exists=exists,stat_matches_record=size==item.get('bytes') if exists else None,payload_hash_independently_rechecked=False))
        rows.append(dict(label=checkpoint.get('label'),step=checkpoint.get('global_step'),files=files,
            actual_serialized_bytes=sum(x['actual_stat_bytes'] for x in files) if files and all(x['file_exists'] for x in files) else None,
            recorded_serialized_bytes=sum(x['recorded_bytes'] for x in files) if files and all(finite(x['recorded_bytes']) for x in files) else None,
            adapter_tensor_bytes=checkpoint.get('adapter_tensor_bytes'),optimizer_rng_tensor_bytes=checkpoint.get('optimizer_rng_tensor_bytes'),
            initial_full_adapter_present=checkpoint.get('initial_full_adapter_present'),writer_and_fsync_seconds=checkpoint.get('seconds'),
            fsync_seconds_nested=checkpoint.get('fsync_seconds'),durability=checkpoint.get('durability'),scope=checkpoint.get('scope'),
            periodic_boundary_in_training=checkpoint.get('label') in ('step-20','step-40','step-60','step-80'),
            exact_mid_step_resume=False,coverage='Standard adapter/optimizer/scheduler/trainer/RNG; gradients, dataloader and generation buffers absent. File hashes are worker-reported, not reopened by reader.'))
    return rows


def source_limits(raw):
    """Read constant budgets from the verified CLOSED worker source without import/eval."""
    def number(node):
        if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)) and not isinstance(node.value,bool):return node.value
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Pow)):
            a,b=number(node.left),number(node.right)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            assert 0<=b<=64;return a**b
        raise ValueError('Nonconstant budget')
    result={}
    for node in ast.parse(raw).body:
        if isinstance(node,ast.Assign):
            for name in node.targets:
                if isinstance(name,ast.Name) and name.id in ('MAX_OUTPUT','MAX_FILE_PAYLOAD','MAX_RECEIPT','MAX_SECONDS','MAX_STEPS'):
                    try:result[name.id]=number(node.value)
                    except ValueError:result[name.id]=None
    return result


def require_terminal_queue(queue,label):
    assert queue.get('label')==label and queue.get('finished_utc'), 'No natural CLOSED queue evidence; no worker or durable output read'


def main(job_path,durable_path,output_path):
    global JOB,DURABLE,OUTPUT,LABEL
    JOB=job_path.resolve();DURABLE=durable_path.resolve();OUTPUT=output_path.resolve();LABEL=JOB.name
    assert JOB.parent==(B/'gpu_queue/jobs').resolve() and LABEL=='baseline32k-unsloth-GRPO-reference-v5'
    assert DURABLE.parent==B.resolve() and DURABLE.name==LABEL
    assert OUTPUT.parent==HERE.resolve() and OUTPUT.name.startswith('baseline32k-unsloth-GRPO-reference-readout-') and OUTPUT.suffix=='.json'
    assert os.sched_getaffinity(0)=={44} and not OUTPUT.exists()
    queue,qref=read(JOB/'receipt.json',2**20);require_terminal_queue(queue,LABEL)
    controller_path=JOB/'worker/controller.json'
    controller,cref=read(controller_path,32*2**20) if controller_path.exists() else ({},None)
    result=dict(schema='baseline32k_unsloth_GRPO_reference_closed_readout_v5',created_UTC=datetime.now(timezone.utc).isoformat(),
        queue=qref,controller=cref,reader=ref(Path(__file__).resolve()),closed_UTC=queue['finished_utc'],queue_exit_code=queue.get('exit_code'),
        queue_reason=queue.get('reason'),passed=False,qualification='Queue CLOSED but terminalparent/result join incomplete; learning and cleanup remain unknown',
        actual_training_result=None,owned_consumer_removed=None,durable_output_metadata_not_opened=True,
        tensor_model_checkpoint_payloads_read=0,framework_GPU_Docker_calls=0,
        cohort='Separate actual103/TF5.8 stock4K/r32/G2/originalmatrixreward/100schedule observer cohort; not original101/TF5.5, nativeSWE,32K or sixGPUdistributedtraining.')
    if not controller.get('finished_UTC'):
        OUTPUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=False,output=ref(OUTPUT))));return
    job,jref=read(JOB/'job.json',2**20);launch,lref=read(JOB/'launch.json',2**20)
    assert job['label']==LABEL and launch['job_sha256']==jref['sha256'] and launch['source_sha256']==job['source_sha256']
    def bound_source(digest):
        matches=[Path(name) for name,sha in job['source_sha256'].items() if sha==digest];assert len(matches)==1
        path=matches[0];assert path.suffix=='.py' and path.parent.resolve()==HERE.resolve()
        reference=ref(path);assert reference['sha256']==digest;return path,reference
    worker,wref=bound_source(EXPECTED_WORKER_SHA);parent,pref=bound_source(EXPECTED_PARENT_SHA)
    limits=source_limits(worker.read_bytes())
    result.update(job=jref,launch=lref,worker=wref,parent=pref,closed_source_limits=limits,
        whole_queue_seconds=queue.get('wall_seconds'),whole_controller_seconds=controller.get('seconds'),
        all7_ingress_locks_verified=controller.get('queue_ingress',{}).get('all7_locks_held'),
        owned_consumer_removed=controller.get('owned_consumer_removed'),cleanup_error=controller.get('cleanup_error'),controller_error=controller.get('error'),
        parent_reported_actual_global_step=controller.get('actual_global_step'),parent_reported_verified_updates=controller.get('verified_genuine_GRPO_updates'),
        checkpoints=[],allocated_compute_GPU_indices=[2],comparison_reserved_GPU_indices=list(range(6)),GPU6_excluded=True)
    path=DURABLE/'reference.json'
    if path.exists():
        inside,iref=read(path);assert inside.get('schema')==EXPECTED_INSIDE_SCHEMA
        receipt_join=controller.get('reference_receipt_sha256')==iref['sha256']
        if controller.get('reference_receipt_sha256'):assert receipt_join, 'Terminal parent/result hash mismatch'
        result.update(actual_reference_receipt=iref,parent_reference_hash_join=receipt_join,durable_output_metadata_not_opened=False,
            actual_training_result=interpret(inside),checkpoints=checkpoint_metadata(DURABLE,inside))
        files=[x for checkpoint in result['checkpoints'] for x in checkpoint['files']]
        result['checkpoint_stat_guards']=dict(recorded_all_files_present=all(x['file_exists'] for x in files),
            all_present_file_bytes_match=all(x['stat_matches_record'] is True for x in files) if files else None,
            actual_serialized_checkpoint_bytes=sum(x['actual_stat_bytes'] or 0 for x in files),
            per_file_tensor_payload_limit=limits.get('MAX_FILE_PAYLOAD'),aggregate_output_limit=limits.get('MAX_OUTPUT'),
            observed_fsync_seconds=[x['fsync_seconds_nested'] for x in result['checkpoints']],
            worker_reported_output_bytes=inside.get('output_regular_file_bytes'),parent_observed_output_bytes=controller.get('observed_output_bytes'),
            source_guard_scope='Verified CLOSED worker source budgets plus reported serialization/fsync and actual file stats. Tensor payload bytes/hash/content not independently loaded; no final-weight/equivalent-quality proof from files.')
        result['passed']=bool(queue.get('exit_code')==0 and controller.get('passed') and controller.get('owned_consumer_removed') and not controller.get('cleanup_error')
            and receipt_join and inside.get('closed') and inside.get('passed') and result['actual_training_result']['actual100_steps_complete']
            and result['actual_training_result']['verified_genuine_effective_updates']>=1
            and {'initial','step-20','step-40','step-60','step-80','final'}<={x['label'] for x in result['checkpoints']}
            and all(x['file_exists'] and x['stat_matches_record'] is True for x in files))
        result['qualification']='Completed actual100step stockreference and auditedfirst/terminal learner updates; no broadconvergence/MFU/bandwidth/equivalent-quality qualification' if result['passed'] else 'Retained CLOSED partial/failed reference or incompleteevidence; no promoted speed or quality result'
    else:
        log=JOB/'worker/consumer.log';tail=''
        if log.exists():
            assert log.stat().st_size<=64*2**20
            with log.open('rb') as file:file.seek(max(0,log.stat().st_size-16384));tail=file.read().decode(errors='replace')
        result.update(actual_reference_receipt=None,consumer_log=ref(log,64*2**20) if log.exists() else None,
            terminal_worker_traceback=tail[tail.rfind('Traceback (most recent call last):'):] if 'Traceback (most recent call last):' in tail else None,
            observed_training_global_steps=None,throughput=None,useful_MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,quality_or_convergence_qualified=False)
    result['board_telemetry']=telemetry(JOB/'worker/telemetry.csv')
    result['exact_common_window_board_energy']=None
    result['limits']=['OnlyGPU2 computes; reserving0-5 isolates comparison anddoesnot mean sixGPUdistributedtraining.',
        'Stepwall excludes step-20/40/60/80 boundarysave; wholetrainingwall includes them. Checkpointfsync is nested insidewriter+fsync; phases are overlappinghost intervals.',
        'Actualserialized checkpointbytes mustcome from recorded+stat measurements; no oldLoRA size/Adam predictions substitute for actualTF5.8 geometry.',
        'NVML boardcounter deltas are sequential unbracketed first-to-last sample scopes; exactwholetraining/common600swindow energy and energy-to-equivalent-quality unknown.',
        'Missing/interrupted evidence remains unknown. Actual100completion or checkpoint files alone do not prove convergence, numericalquality,32K performance or a hardwarelimit.']
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=result['passed'],qualification=result['qualification'],output=ref(OUTPUT))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',action='store_true')
    parser.add_argument('--job',type=Path);parser.add_argument('--durable',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.closed:
        if args.job is None or args.durable is None or args.output is None:parser.error('--closed requires explicit --job --durable --output')
        main(args.job,args.durable,args.output)
    else:print('{"default_off":true,"framework_GPU_Docker_payload_calls":0,"running_outputs_read":false}')
