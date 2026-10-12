"""Default-off CPU reader for CLOSED observer-only corrected large native pilot."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

MAX_BYTES=32*2**20

def read(path):
    before=path.stat();assert before.st_size<=MAX_BYTES
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat_stable=True)

def log_tail(path):
    if not path.exists():return None
    before=path.stat()
    with path.open('rb') as f:
        f.seek(max(0,before.st_size-16384));raw=f.read(16384)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(path=str(path),bytes=before.st_size,tail_utf8=raw.decode(errors='replace'),full_hash=None)

def summarize_placement(row):
    def inventory(items):
        by_device={}
        for item in items:
            device=item['device'];entry=by_device.setdefault(device,dict(tensors=0,bytes=0,trainable_bytes=0))
            entry['tensors']+=1;entry['bytes']+=item['bytes']
            if item.get('trainable'):entry['trainable_bytes']+=item['bytes']
        return by_device
    return dict(label=row['label'],hf_device_map=row.get('hf_device_map'),
        actual_hf_device_map_present=row.get('actual_hf_device_map_present'),
        actual_parameter_CUDA_indices=row.get('actual_parameter_CUDA_indices'),
        admitted_CUDA_indices=row.get('admitted_CUDA_indices'),
        used_parameter_CUDA_indices=row.get('used_parameter_CUDA_indices'),
        unused_parameter_CUDA_indices=row.get('unused_parameter_CUDA_indices'),
        all_admitted_cards_have_parameters=row.get('all_admitted_cards_have_parameters'),
        simultaneous_compute_qualified=row.get('simultaneous_compute_qualified'),
        parameters_by_device=inventory(row.get('parameters',[])),
        buffers_by_device=inventory(row.get('buffers',[])),
        optimizer_by_device=inventory(row.get('optimizer_tensors',[])),
        CPU_optimizer_step_scalar_count=sum(x.get('CPU_step_scalar',False) for x in row.get('optimizer_tensors',[])),
        tied_embedding_head=row.get('tied_embedding_head'),embedding_device=row.get('embedding_device'),
        head_device=row.get('head_device'),scope=row.get('scope'),
        inventory_bytes_scope='Retainednamedobjectentries; aliasesmayrepeat, notuniquephysicalallocation orbandwidth.')


def analyze(job):
    job=job.resolve();receipt=job/'receipt.json'
    if not receipt.exists():
        return dict(status='NOT_CLOSED',passed=False,sustained_dispatch_allowed=False,
                    reason='Queue receipt missing; no live output was read.')
    q,qr=read(receipt);j,jr=read(job/'job.json');l,lr=read(job/'launch.json')
    assert q['label']==j['label']==job.name and j['gpus']==l['gpus']==q['gpus']==list(range(6))
    assert l['job_sha256']==jr['sha256'] and l['source_sha256']==j['source_sha256']
    assert 'finished_utc' in q
    output=job/'worker';evidence=[qr,jr,lr]
    if not (output/'controller.json').exists():
        return dict(status='CLOSED_CONTROLLER_RECEIPT_MISSING',passed=False,
            sustained_dispatch_allowed=False,queue=q,evidence=evidence,
            first_error='Controller closed withoutdurable receipt; startup/cleanup unknown.',logs=[log_tail(job/'log.txt')])
    parent,pr=read(output/'controller.json');evidence.append(pr)
    assert parent.get('finished_UTC') and 'exit_code' in parent
    if parent['exit_code']!=q['exit_code']:
        assert q['exit_code']!=0, 'Successfulqueue exit contradictsparent'
    command=q['command'];ap_path=Path(command[command.index('--admission')+1]);ap,ar=read(ap_path);evidence.append(ar)
    assert j['source_sha256'][str(ap_path)]==ar['sha256']
    assert ap['queue_label']==job.name and ap['measurement_mode']=='pilot'
    assert ap['boot_id']==l['boot_id'] and ap['GPU_UUIDs']==l['uuids']
    assert all(j['source_sha256'][path]==digest for path,digest in ap['source_sha256'].items())
    common=dict(status='CLOSED_PILOT',queue_exit=q['exit_code'],queue_reason=q['reason'],queue_timed_out=q['timed_out'],
        queue_seconds=q['wall_seconds'],finished_UTC=q['finished_utc'],parent_passed=parent['passed'],
        parent_seconds=parent['seconds'],owned_consumer_removed=parent.get('owned_consumer_removed'),
        parent_error=parent.get('error'),parent_cleanup_error=parent.get('cleanup_error'),
        current_keeper=dict(name=ap.get('current_keeper_name'),ID=ap.get('current_keeper_id'),
            expiry_UTC=ap['keeper_deadline_UTC'],runtime_receipt=ap['copied_runtime_receipt']),
        allocation=dict(physical_GPU_indices=l['gpus'],UUIDs=l['uuids'],CPU_ids=l['cores'],boot_id=l['boot_id']),
        source_launch_admission_join=True,evidence=evidence)
    durable=Path(parent.get('durable_output',str(output)))
    assert durable.is_absolute()
    result_path=durable/'reference.json'
    if not result_path.exists():
        common.update(passed=False,sustained_dispatch_allowed=False,
            first_error=parent.get('error') or 'No durablemodelresult',
            logs=[log_tail(output/'consumer.log'),log_tail(job/'log.txt')],
            qualification='No model fit/update/numerical fallback invented.')
        return common
    r,rr=read(result_path);assert r.get('closed') is True;evidence.append(rr)
    assert parent.get('reference_receipt_sha256')==rr['sha256']
    assert parent.get('actual_global_step')==r.get('actual_global_step')
    assert parent.get('verified_genuine_GRPO_updates')==r.get('verified_genuine_GRPO_updates')
    steps=r.get('steps',[]);verified=[x for x in steps if x.get('genuine_effective_update') is True]
    # Completion requires real positiveLR, finite/nonzero learner gradient andfiniteparameterdelta.
    genuine=bool(r.get('verified_genuine_GRPO_updates',0)>=1 and verified and all(
        x.get('parameter_audit_performed') is True and x.get('finite_gradients') is True and
        x.get('finite_parameters') is True and x.get('actual_nonzero_GRPO_signal') is True and
        x.get('gradient_norm',0)>0 and x.get('parameter_delta_L2',0)>0 and
        any(rate>0 for rate in x.get('learning_rates',[])) for x in verified))
    packed=[dict(label=x['label'],packed_module_count=x['packed_module_count'],
        all_original_base_scales_frozen=all(y['base_and_scales_frozen'] for y in x['modules']),
        all_native_W4_group32_BF16=all(y['bits']==4 and y['group_size']==32 and y['dtype']=='torch.bfloat16' for y in x['modules']),
        all_packed_weights_scales_CUDA=all(str(z['device']).startswith('cuda:') for y in x['modules'] for z in y['weights'].values()),
        devices=sorted({z['device'] for y in x['modules'] for z in y['weights'].values()}),
        original_ignored_dense_modules=x['original_ignored_dense_modules']) for x in r.get('packed_audits',[])]
    packed_ok=bool(len(packed)>=2 and all(x['packed_module_count']==410 and
        x['all_original_base_scales_frozen'] and x['all_native_W4_group32_BF16'] and
        x['all_packed_weights_scales_CUDA'] for x in packed))
    # Preserve literal residency/packed evidence; pass ofstrictworker is scoped toits audits.
    seq=[dict(call=x['call'],**row) for x in r.get('sequence_occupancy',[]) for row in x['rows']]
    cap_ok=bool(seq and all(x['combined_tokens']<=32768 for x in seq))
    actual_steps=r.get('actual_global_step');fit=bool(r.get('passed') and actual_steps and seq and cap_ok and packed_ok and
        all(x['prompt_tokens']>=30720 for x in seq))
    cleanup=parent.get('owned_consumer_removed') is True and not parent.get('cleanup_error')
    ready=bool(q['exit_code']==0 and parent['passed'] and r['passed'] and genuine and fit and cleanup)
    rewards=[dict(group=i+1,components=x.get('components'),total_rewards=x.get('total_rewards'),
                  population_std=x.get('population_std'),coverage_known=x.get('coverage_known'),
                  completion_sha256=x.get('completion_sha256')) for i,x in enumerate(r.get('reward_groups',[]))]
    common.update(passed=ready,sustained_dispatch_allowed=False,sustained_qualification_dependency_passed=ready,
        sustained_dependency=dict(genuine_update_verified=genuine,natural_near32Kpilot_fit=fit,packed_original_model_audit=packed_ok,
             observed_combined_cap_pass=cap_ok,owned_cleanup_verified=cleanup,
             new_root_owners_leases_resource_admission_required=True),
        consumer_passed=r['passed'],consumer_stage=r['stage'],consumer_seconds=r['seconds'],
        actual_global_step=actual_steps,verified_genuine_updates=r.get('verified_genuine_GRPO_updates'),
        actual_optimizer_calls=r.get('actual_optimizer_calls'),actual_rollout_calls=r.get('actual_rollout_calls'),
        steps=steps,unknown_update_coverage_count=r.get('unknown_update_coverage_count'),reward_groups=rewards,
        actual_sequence_occupancy=seq,combined_min=min((x['combined_tokens'] for x in seq),default=None),
        combined_max=max((x['combined_tokens'] for x in seq),default=None),
        generation_calls=[{k:x.get(k) for k in ('status','actual_prompt_tensor_shape','actual_max_new_tokens',
            'actual_combined_upper_bound','effective_EOS','effective_PAD','host_call_seconds')} for x in r.get('generation',[])],
        loss_masks=dict(rows=len(r.get('loss_inputs',[])),
            active_completion_tokens=sum(x.get('active_completion_tokens',0) for x in r.get('loss_inputs',[])),
            completion_slots=sum(x.get('completion_slots',0) for x in r.get('loss_inputs',[])),
            nonzero_advantage_rows=sum(bool(x.get('nonzero_advantages')) for x in r.get('loss_inputs',[])),
            finite_advantages=all(x.get('finite_advantages') is True for x in r.get('loss_inputs',[]))),
        training_wall_seconds=r.get('training_wall_seconds'),timing_scope=r.get('timing_scope'),
        hardware=r.get('hardware'),model_revision=r.get('model_revision'),loaded_4bit=r.get('loaded_4bit'),
        model_hf_device_map=r.get('model_hf_device_map'),packed_model_audit=packed,
        trainable_inventory=dict(parameters=r.get('trainable_parameters'),tensor_count=r.get('trainable_tensor_count'),bytes=r.get('trainable_bytes'),devices=r.get('trainable_devices')),
        placement_audits=[summarize_placement(x) for x in r.get('placement_audits',[])],CPU_activation_offload=r.get('CPU_activation_offload'),
        functional_boundary_counts=r.get('functional_boundary_guard',{}).get('counts'),
        native_EOS_contract=r.get('EOS_contract'),native_attention_backend=r.get('gemma512_attention_backend'),
        effective_GRPOConfig=r.get('effective_GRPOConfig_after_trainer'),
        per_device_Torch_allocated_bytes=r.get('per_device_max_Torch_allocated_bytes'),
        per_device_Torch_reserved_bytes=r.get('per_device_max_Torch_reserved_bytes'),
        output_bytes=parent.get('observed_output_bytes'),output_limit_scope=parent.get('output_limit_scope'),
        actual_window_begin=r.get('measurement',{}).get('begin'),
        actual_measured_window_cycles=len(r.get('measurement',{}).get('cycles',[])),
        first_error=r.get('error') or parent.get('error'),traceback=r.get('traceback'),
        source_control_adapter=r.get('sustained_control_adapter'),
        qualification=dict(primitive_attention='Retainedarchitecture-specificoperationsseparate',
            pilot_completecycles=ready,pilot_quality=False,wholemodel_numerics=False,
            broader_quality=False,sustained_MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None,
            board_energy=None,time_to_equivalent_quality=None,speedup=None),
        next_action=('Rootmayadmitprepreparedsustained900samecohort afterfreshlease/resources/sourcepinchecks; noautolaunch.' if ready else
            'Hold sustaineddispatch. Diagnose firstlocalactualfailure ormissinggenuine signal; noforcedrewardorblindretry.'),
        logs=[log_tail(output/'consumer.log'),log_tail(job/'log.txt')] if not ready else [])
    return common

def main(args):
    report=analyze(args.job)
    report.update(schema='baseline32k_large_native_placement_observer_closed_readout_v1',
        created_UTC=datetime.now(timezone.utc).isoformat(),reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        CPU_only=True,framework_GPU_Docker_queue_calls=0,
        cohort='Native31BCTQAT/r32/G2/beta0/LongBenchMCQA near32K; distinctfromofficialmatrixbaseline.',
        live_outputs_read=False)
    assert not args.output.exists()
    raw=json.dumps(report,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=MAX_BYTES
    args.output.write_text(raw)
    print(json.dumps(dict(status=report['status'],output=str(args.output),
        sustained_dependency_passed=report.get('sustained_qualification_dependency_passed',False))))
    return 0 if report['status'].startswith('CLOSED_') else 2

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--job',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.run:
        assert args.job is not None and args.output is not None
        raise SystemExit(main(args))
    print('{"default_off":true,"GPU_framework_Docker_queue_calls":0,"live_outputs_read":false}')
