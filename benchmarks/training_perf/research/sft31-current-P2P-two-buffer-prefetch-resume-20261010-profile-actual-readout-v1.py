"""Default-off completed P2P profile source/metadata closure. Trace stat only."""
import argparse, ast, hashlib, importlib.util, json, os, resource, signal, sys, time
from datetime import datetime, timezone
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
PREFIX='sft31-current-P2P-two-buffer-prefetch-resume-20261010-'
JOB_LABEL='sft31_current_forward_P2P_two_buffer_prefetch_Adam1_profile_rank2_resume_20261010_v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/JOB_LABEL
ACTIVE=JOB/'worker/candidate'
AP=H/(PREFIX+'profile-admitted-plan-v1.json')
MF=H/(PREFIX+'profile-queue-manifest-v1.json')
ADMISSION=H/(PREFIX+'profile-root-actual-admission-v1.json')
AP_SHA='1bc85aef6b72fa4c573cbec92a8d02c559d941782d7424cf0af4810583e08958'
MF_SHA='1d39083771f920a26093d59882827427ad66103605d16c80a3d9c68e8b33e8b9'
EXPECTED_BODY='26702408b07b40b6484fac51b5147f0f95d759c469e9d5daf9daafb5b0b5ceca'
CAP=3346366464
COST=dict(CPU=44,math_threads=1,RAM_bytes=4*2**30,wall_seconds=120,source_phase_seconds=60,
    source_archive_bytes=100*2**20,max_single_source_bytes=16*2**20,metadata_source_bytes=15*2**20,
    tensor_payload_bytes=0,raw_trace_bytes=0,report_bytes=2*2**20)
PROVIDER=H/(PREFIX+'actual-readout-v1.py')

def require(value,message):
    if not value:raise ValueError(message)

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def bind():
    prior=load(PROVIDER,'retained_successful_P2P_scalar_helpers_only')
    module=prior.bind_runtime()
    module.COST=COST;module.helper.base.COST=COST
    module.PREFIX,module.JOB_LABEL,module.PREP=PREFIX,JOB_LABEL,H/(PREFIX+'profile-preparation-v1.json')
    # Reuse the real P2P slot/issue validator, not the earlier failed export chain.
    raw=prior.RUNTIME.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='close')
    original=ast.get_source_segment(raw,node)
    command='[str(ROOT / "benchmarks/.venv/bin/torchrun"),"--standalone","--nproc-per-node=6","--",str(HERE/(PREFIX+"profile-worker-v1.py")),"--run","--plan",review["GPU_AP"]["path"],"--mode","candidate","--output","{output}"]'
    seams=(
      ('"centered_attention"}', '"centered_attention","two_buffer_prefetch"}'),
      ('and admission["actual_worker_admission_passed"] and admission["actual_pristine_historical_admission_passed"]\n            and admission["actual_queue_validation_passed"]', 'and admission["passed"] and admission["qualification"] == "ALL_HELD"'),
      ('PREFIX+"worker-v1.py"','PREFIX+"profile-worker-v1.py"'),
      ('plan["held_commands"]["rank"]',command),
      ('CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD','FORWARD_P2P_PREFETCH_ADAM1_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD'),
      ('and summary["original_first_productive_update"]','and summary["rank2_complete_update_profile"] and summary["forward_P2P_prefetch"]\n            and summary["original_first_productive_update"]'),
      ('result["profiled_repetition"] is None','result["profiled_repetition"] == 1'),
      ('not result["diagnostic_timing"]','result["diagnostic_timing"] is True'),
      ('runtime["executed_SFT_source_sha256"] == proof["executed_training_source_sha256"]','runtime["executed_SFT_source_sha256"] == EXPECTED_BODY'),
      ('and not row["profiled"]','and row["profiled"] is (rank==2 and i==1)'),
      ('and ready["raw_owner_bytes"] == helper.LOCAL','and ready["raw_owner_bytes"] == CAP'),
      ('CLOSED_CENTERED_BF16_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN','CLOSED_P2P_PREFETCH_PROFILE_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN'))
    changed=prior.replace(original,seams)
    module.CAP,module.EXPECTED_BODY=CAP,EXPECTED_BODY
    exec(compile(changed,str(__file__)+':whole_retained_metadata_inverse','exec'),module.__dict__)
    module.PROFILE_CLOSE_SEAMS=seams
    return module

def observer(companion,boot,witness,actual,child,plan):
    require(companion['schema']=='sft31_complete_update_scalar_sources_v1' and companion['rank']==2
      and companion['pid']==boot['pid']==witness['rank_PID'] and companion['boot_id']==witness['boot_id']
      and companion['profile_update']==1 and companion['executed_source_fork_sha256']==EXPECTED_BODY,
      'Selected actual rank2 pid/boot/source/update companion')
    require(companion['original_methods_restored'] and companion['tensor_values_captured']==0
      and companion['tensor_references_retained']==0 and companion['new_CUDA_synchronization_calls']==0
      and companion['prefetch_policy_modified'] is False
      and all(companion[k] is False for k in ('record_shapes','with_stack','profile_memory','FunctionEvent_decoding','key_averages_table')),
      'Guarded restored observer export; no tensor/shapes/additional device joins')
    counts={'_issue':118,'_retire_current':118,'enter_layer':120,'prefetch_next':120,'check_current_bytes':120}
    require(companion['P2P_prefetch_profile_calls']==counts,'Actual five passive P2P method counters')
    calls=companion['module_calls'];require(0<len(calls)<=plan['profile']['owned_call_cap'],'Bounded scalar ancestry calls')
    for i,c in enumerate(calls):
      require(c['ordinal']==i and c['rank']==2 and c['repetition']==1 and c['input_metadata']==[]
        and c['source_phase'] in ('forward','backward'),'Actual scalar-only rank2 ancestry')
    fill=companion['deterministic_fill_uninitialized_scope']
    require(all(type(fill[k]) is bool for k in ('before_profile','first_manual_forward','first_manual_backward','after_restore'))
      and fill['policy_mutated_by_observer'] is False,'Read-only fill property observations')
    row=actual['rows'][1];row_start=datetime.fromisoformat(row['started_utc']);row_end=datetime.fromisoformat(row['ended_utc'])
    require(datetime.fromisoformat(child['started_utc'])<=row_start<row_end<=datetime.fromisoformat(child['finished_utc']),
      'Profiled rank2 actual row is inside child UTC')
    values=[]
    for key in ('before_profile','after_profile'):
      a=companion['clock_anchors'][key]
      require(all(type(a[k]) is int for k in ('monotonic_before_ns','realtime_ns','monotonic_after_ns'))
        and a['monotonic_before_ns']<=a['monotonic_after_ns'],'Clock anchor brackets')
      require(row_start<=datetime.fromtimestamp(a['realtime_ns']/1e9,timezone.utc)<=row_end,'Clock anchor within row')
      values.append(a['realtime_ns'])
    require(values[0]<values[1],'Ordered host anchors')
    trace=ACTIVE/'rank2.trace.json';st=trace.stat()
    require(0<st.st_size==companion['trace_bytes']<=plan['profile']['trace_cap_bytes'],'Trace stat/export1GiB cap')
    require(not any((ACTIVE/f'rank{rank}.trace.json').exists() or (ACTIVE/f'rank{rank}.critical-modules.json').exists()
      for rank in range(6) if rank!=2),'Rank2-only profile exports')
    return dict(rank=2,pid=boot['pid'],boot_id=companion['boot_id'],executed_source_sha256=EXPECTED_BODY,
      P2P_prefetch_profile_calls=counts,manual_calls={'forward':120,'backward':60},
      manual_count_scope='Actual frozen export guard requires120FW/60VJP plus owned and retained restoration before writing companion.',
      scalar_module_calls=len(calls),scalar_module_properties=len(companion['module_properties']),
      deterministic_fill_uninitialized_scope=fill,clock_anchors=companion['clock_anchors'],
      host_anchor_interval_seconds=(values[1]-values[0])/1e9,trace=dict(path=str(trace),dev=st.st_dev,ino=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns),
      trace_sha256=None,raw_trace_bytes=0,trace_write_seconds=companion['trace_write_seconds'],
      annotations='Actual method count/guard evidence. Inner CPU labels and NCCL/compute overlap require separately admitted raw trace parse.')

def close(module,meta):
    plan=meta.read(AP,{'sha256':AP_SHA});manifest=meta.read(MF,{'sha256':MF_SHA});admission=meta.read(ADMISSION)
    require(admission['AP']==meta.pins[str(AP)] and admission['MF']==meta.pins[str(MF)]
      and admission['passed'] and len(plan['source_sha256'])==471 and len(manifest['source_sha256'])==472,
      'Exact actual root AP471/MF472 admission')
    require(manifest['source_sha256']=={**plan['source_sha256'],str(AP):AP_SHA},'Actual exact MF adds AP only')
    profile=plan['profile'];require(profile['selected_rank']==2 and profile['productive_update']==1
      and profile['total_productive_Adam_updates']==1 and profile['complete_update'] and profile['new_CUDA_synchronizations']==0,
      'Original genuine Adam1 complete rank2 passive instrumentation')
    # Execute the actual source factory, without admission/framework/CUDA, to join generated tensor body.
    worker=load(H/(PREFIX+'profile-worker-v1.py'),'actual_frozen_profile_factory_source_only')
    source=Path(plan['selected_worker_snapshot']).read_text()
    body=worker.training_source(source,'candidate')
    require(hashlib.sha256(body.encode()).hexdigest()==EXPECTED_BODY,'Actual generic tensor-source factory body identity')
    review={'root_authorized_after_C0':True,'GPU_AP':meta.pins[str(AP)],'GPU_MF':meta.pins[str(MF)],
      'GPU_source_admission':meta.pins[str(ADMISSION)],'lease_provider':{'path':str(module.helper.base.PROVIDER),'sha256':hashlib.sha256(module.helper.base.PROVIDER.read_bytes()).hexdigest()}}
    result=module.close(review,meta)
    if not result['runtime_metadata_closure_passed']:return result
    order=meta.read(ACTIVE/'all-rank-prefetch-closure.json')
    require(order['passed'] and order['raw_issue_ledger_matches'] and len(order['records'])==6,'Actual all6 raw issue order closure')
    ledgers=[r['issue_ledger'] for r in order['records']];require(all(v==ledgers[0] for v in ledgers),'Exact crossrank issue metadata order')
    for rank,record in enumerate(order['records']):
      raw=meta.read(ACTIVE/f'raw-resident-route-rank{rank}.json')
      require(record==raw['stats']['two_buffer_prefetch'],'Controller record joins actual rank own-slot receipt')
    companion=meta.read(ACTIVE/'rank2.critical-modules.json')
    require(meta.pins[str(ACTIVE/'rank2.critical-modules.json')]['bytes']<=8*2**20,'8MiB companion bound')
    actual=meta.read(ACTIVE/'result.json');boot=meta.read(ACTIVE/'rank2.boot.json');startup=meta.read(ACTIVE/'lease-startup-rank2.json');child=meta.read(ACTIVE/'receipt.json')
    result['rank2_profile_observer']=observer(companion,boot,startup['queue_ancestor_lease_witness'],actual['per_rank'][2],child,plan)
    artifact_bytes=sum(p.stat().st_size for p in (JOB/'worker').rglob('*') if p.is_file())
    require(artifact_bytes<=profile['artifact_cap_bytes'],'Whole worker2GiB artifact stat cap')
    result['artifact_stat_bytes']=artifact_bytes
    finite=meta.pinned(profile['previous_P2P_finite_execution'])
    require(finite['finite_execution_return_observed'] and all(finite['source_contract_gates_returned'].values())
      and finite['successful_exported_tensor_evidence_closure'] is False,'Actual finite-return prerequisite, detailed export held')
    result['previous_finite_execution_scope']={'ref':profile['previous_P2P_finite_execution'],'returned_gates':finite['source_contract_gates_returned'],
      'successful_exported_tensor_evidence_closure':False,'current_profile_independent_state_pass':False}
    result['all6_issue_order_closed']=True;result['profile_timings_diagnostic_only']=True
    result['source_archive_closure']['schema']='actual_P2P_prefetch_profile_current_archive_source_closure_v1'
    result['all6_current_saved_state_independent_finite']=None
    result['limits'].extend(['Rank2 instrumentation and trace export inflate UTC row durations; producer loop/rowUTC/host anchors are different diagnostic scopes, not controlled speed.',
      'Previous P2P finite execution returned gates but detailed exported hashes were lost at serialization. This profile has no fresh independent state scan.',
      'No raw trace events parsed: actual raw NCCL/compute overlap, wait attribution, achieved occupancy and physical bandwidth remain unknown.'])
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print('{"default_off":true,"raw_trace_bytes":0,"GPU_calls":0}');return
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
      and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU44/math1/noCUDA')
    resource.setrlimit(resource.RLIMIT_AS,(COST['RAM_bytes'],)*2);signal.alarm(COST['wall_seconds'])
    module=bind();meta=module.Metadata();began=time.monotonic();out=H/(PREFIX+'profile-actual-readout-v1.json');require(not out.exists(),'Append-only actual closure')
    try:result=close(module,meta)
    except (ValueError,KeyError,FileNotFoundError) as error:
      result=dict(status='P2P_PROFILE_METADATA_CLOSURE_HELD',runtime_metadata_closure_passed=False,
        failure={'type':type(error).__name__,'message':str(error)[:4096]},limits=['Missing evidence is unknown. No raw trace/tensor retry.'])
    result.update(schema='P2P_complete_Adam1_profile_actual_source_metadata_closure_v1',closed_utc=datetime.now(timezone.utc).isoformat(),
      reader_source={'path':str(Path(__file__).resolve()),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
      qualification=module.QUALIFICATION,actual_metadata=meta.pins,metadata_logical_read_bytes=meta.bytes,
      source_phase_logical_hash_read_bytes=meta.source_pass.bytes if hasattr(meta,'source_pass') else 0,
      tensor_reference_rawtrace_payload_bytes=0,framework_imports=0,GPU_calls=0,wall_seconds=time.monotonic()-began,
      retained_close_exact_inverse_seams=len(module.PROFILE_CLOSE_SEAMS),cost=COST)
    require(not any(k in sys.modules for k in ('torch','triton','numpy','transformers','safetensors')),'Standard library only')
    raw=json.dumps(result,indent=2,sort_keys=True)+'\n';require(len(raw.encode())<=COST['report_bytes'],'2MiB readout cap');out.write_text(raw)
    md=H/(PREFIX+'profile-actual-readout-v1.md');require(not md.exists(),'Append-only decision')
    md.write_text(('PASS' if result['runtime_metadata_closure_passed'] else 'HELD')+' completed P2P rank2 profile source/runtime closure.\n\n'+
      'Original warm/reset/batch0/Adam1 arithmetic and all6 lease/UUID/counter/cleanup scopes are checked. Rank2-only source-correlated observer captures are diagnostic. Rawtrace is stat only; current saved-state values and actual overlap remain unknown. No quality/speed/600s or hardware-limit promotion.\n\n'+json.dumps({k:result.get(k) for k in ('failure','metadata_logical_read_bytes','source_phase_logical_hash_read_bytes','wall_seconds')})+'\n')
    print(json.dumps({'runtime_metadata_closure_passed':result['runtime_metadata_closure_passed'],'failure':result.get('failure'),'source_hash_bytes':result['source_phase_logical_hash_read_bytes'],'metadata_bytes':meta.bytes,'seconds':result['wall_seconds']}));signal.alarm(0)

if __name__=='__main__':main()
