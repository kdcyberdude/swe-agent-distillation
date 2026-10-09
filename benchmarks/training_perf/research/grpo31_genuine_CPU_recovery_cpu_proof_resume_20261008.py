"""Synthetic source/API/archive proof only; no actual retained density is read."""
import argparse
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import FunctionType,SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import grpo31_genuine_CPU_recovery_resume_20261008 as r
checks=[]


def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)


def rejects(name,fn):
    try:fn()
    except (ValueError,TypeError):checks.append(name);return
    raise AssertionError(name)


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    import grpo31_genuine_readout_v4_resume_20261008 as original
    derived,seams=r.recovery_tree(original._tree)
    check('exact_offline_receipt_phase_attempt_status_source_seams',all(n==1 for n in seams.values()))
    old={n.name:n for n in original._tree.body if isinstance(n,ast.FunctionDef)}
    new={n.name:n for n in derived.body}
    # Density loops remain exactly original, including denominator and all-action thresholds.
    oldloops=[n for n in old['assess'].body if isinstance(n,ast.For) and ast.unparse(n.iter).startswith('enumerate(zip(agents, learning, cases')]
    newloops=[n for n in new['assess'].body if isinstance(n,ast.For) and ast.unparse(n.iter).startswith('enumerate(zip(agents, learning, cases')]
    check('all_action_native_density_loop_AST_exact',len(oldloops)==len(newloops)==1 and ast.dump(oldloops[0],include_attributes=False)==ast.dump(newloops[0],include_attributes=False))
    check('original_thresholds_and_denominator_retained',"thresholds_unchanged'] == dict(mean_abs=0.02, max_abs=0.1)" in ast.unparse(newloops[0]) and 'zip(verified[\'current_native_logprobs\'], behavior, strict=True)' in ast.unparse(newloops[0]))
    nspace={**original.__dict__};exec(compile(derived,str(HERE/'synthetic-recovery.py'),'exec'),nspace)
    # Complete archive admission on fabricated receipts/launch; protected real prep metadata only.
    prepared=r.read(original.GPU_PREP);prepared_manifest=r.read(original.MANIFEST_PREP)
    plan=copy.deepcopy(prepared);plan.update(default_off=False,dispatch_admitted=True,root_source_admission=dict(path=str(HERE/'synthetic-source-review.json'),sha256='review-digest'))
    plan['source_sha256'][str(HERE/'synthetic-source-review.json')]='review-digest'
    job=copy.deepcopy(prepared_manifest);job.update(default_off=False,dispatch_admitted=True,dispatch_allowed=True)
    job['source_sha256']={**plan['source_sha256'],str(original.GPU_PLAN):'plan-digest'}
    command=[x.replace('{output}',str(original.JOB/'worker')) for x in job['command']]
    receipt=dict(exit_code=1,reason='completed',timed_out=False,wall_seconds=502,command=command,gpus=[2,3,4,5],label=job['label'])
    inventory=dict(gpus=[dict(uuid='synthetic-GPU'+str(i)) for i in range(7)])
    uuids=[inventory['gpus'][i]['uuid'] for i in (2,3,4,5)]
    launch=dict(command=command,gpus=[2,3,4,5],uuids=uuids,environment=dict(CUDA_VISIBLE_DEVICES=','.join(uuids)),cores=list(range(21)),job_sha256='manifest-digest',source_sha256=job['source_sha256'])
    spec=dict(GPU_manifest=dict(path=str(HERE/'synthetic-manifest.json'),sha256='manifest-digest'),GPU_admitted_plan=dict(path=str(original.GPU_PLAN),sha256='plan-digest'))
    fake={str(original.JOB/'job.json'):job,str(original.JOB/'receipt.json'):receipt,str(original.JOB/'launch.json'):launch,str(ROOT/'grpo_workstation_lab/inventory/hardware.json'):inventory,
        str(original.MANIFEST_PREP):prepared_manifest,str(original.GPU_PREP):prepared,str(original.GPU_PLAN):plan,str(HERE/'synthetic-manifest.json'):job,str(HERE/'synthetic-source-review.json'):{}}
    hashes={**job['source_sha256'],str(original.JOB/'job.json'):'manifest-digest',str(HERE/'synthetic-manifest.json'):'manifest-digest'}
    hashes.update({str(original.JOB/'sources'/digest):digest for digest in job['source_sha256'].values()})
    def fake_pin(value):
        r.require(hashes[value['path']]==value['sha256'],'Synthetic pin mismatch');return fake[value['path']]
    archive_ns=dict(original.__dict__,read=lambda path:fake[str(path)],sha=lambda path:hashes[str(path)],pin=fake_pin)
    exec(compile(derived,str(HERE/'synthetic-recovery.py'),'exec'),archive_ns)
    check('full_synthetic_failed_receipt_archive_launch_source_contract_PASS',archive_ns['archive_gate'](spec)[2] is receipt)
    for field,value in [('exit_code',0),('wall_seconds',3601),('timed_out',True),('reason','timeout')]:
        prior=receipt[field];receipt[field]=value;rejects('synthetic_archive_reject_'+field,lambda:archive_ns['archive_gate'](spec));receipt[field]=prior
    prior=launch['source_sha256'];launch['source_sha256']={};rejects('synthetic_archive_reject_changed_source_closure',lambda:archive_ns['archive_gate'](spec));launch['source_sha256']=prior
    prior=launch['environment']['CUDA_VISIBLE_DEVICES'];launch['environment']['CUDA_VISIBLE_DEVICES']='foreign';rejects('synthetic_archive_reject_changed_UUIDs',lambda:archive_ns['archive_gate'](spec));launch['environment']['CUDA_VISIBLE_DEVICES']=prior
    phase=dict(schema='grpo31_genuine_one_episode_phase_v1',completed=False,error=dict(type='ValueError',message='Original episode did not complete; retain failure'),wall_seconds=502,
        original_episode_seconds=1800,planned_group_denominator=6,service_manifests=dict(acting={},summary={}),service_owners=dict(acting={},summary={}),service_launch_monotonic=dict(acting=1,summary=1),
        controller_resources=dict(address_space_limit_bytes=4*2**30,peak_RSS_bytes=1024,CPU_affinity=[20],service_host_RAM_GiB=128,episode_host_RAM_GiB=4,Docker_host_RAM_GiB=8),
        closures=dict(episode=dict(terminal_observed=True),Docker=dict(reconciled=True),acting=dict(private_TMP=dict(created=True,removed=True)),summary=dict(private_TMP=dict(created=True,removed=True))),
        optimizer_admission=False,K6_admission=False,full_cycle_admission=False,quality_admission=False,performance_qualified=False)
    check('exact_failed_phase_metadata_accepted',nspace['complete_result_gate'](phase) is phase)
    for field,value in [('completed',True),('error',dict(type='RuntimeError',message='Other failure')),('wall_seconds',3501),('full_cycle_admission',True)]:
        bad=copy.deepcopy(phase);bad[field]=value;rejects('failed_phase_reject_'+field,lambda bad=bad:nspace['complete_result_gate'](bad))
    binding={name:dict(original_service_owner=dict(unit=name,invocation_id='epoch-'+name)) for name in ('acting','summary')}
    for name in ('acting','summary'):phase['closures'][name]['terminal']=dict(unit=name,state='inactive',main_pid=0,invocation_id='')
    phase['closures']['episode'].update(no_unverified_signal=True,queue_leases_retained_through_wait=True,observed=dict(ActiveState='failed',MainPID='0',ControlGroup=''))
    phase['closures']['Docker']['owned_after']=[]
    r.strict_closed_epoch(phase,binding);check('strict_archived_owned_closure_positive',True)
    for name,field,value in [('acting','main_pid',42),('summary','state','active'),('acting','invocation_id','foreign')]:
        bad=copy.deepcopy(phase);bad['closures'][name]['terminal'][field]=value;rejects('archived_closure_reject_'+name+'_'+field,lambda bad=bad:r.strict_closed_epoch(bad,binding))
    bad=copy.deepcopy(phase);bad['closures']['Docker']['owned_after']=['live'];rejects('archived_closure_reject_Docker_live',lambda:r.strict_closed_epoch(bad,binding))
    # Exact pure-source hosted wrapper and original projection body, fake JSON only.
    projection,pns=r.projection_namespace()
    messages=[dict(role='system',content='system',extra='remove',missing=None),dict(role='user',content='task'),dict(role='assistant',content='text',reasoning_content='remove',thinking_blocks=[],tool_calls=None)]
    visible,identity=pns['project'](pns['installed_prepare'](),messages)
    check('exact_original_bound_wrapper_and_neutral_method_identity',identity['set_cache_control'] is None and identity['original_qualname']=='LitellmModel._prepare_messages_for_api')
    check('pure_projection_same_original_hosted_transform',visible==[dict(role='system',content='system'),dict(role='user',content='task'),dict(role='assistant',content='text')])
    check('raw_projection_input_unchanged',messages[0]['extra']=='remove' and messages[2]['reasoning_content']=='remove')
    rejects('structured_assistant_content_guard_preserved',lambda:pns['project'](pns['installed_prepare'](),[dict(role='assistant',content=[dict(type='text',text='x')])]))
    with tempfile.TemporaryDirectory() as temporary:
        run=Path(temporary);raw=dict(config=dict(model=dict(set_cache_control=None)),messages=messages)
        (run/'trajectory.json').write_text(json.dumps(raw));(run/'context_requests.jsonl').write_text(json.dumps(dict(request_kind='agent',messages=visible[:2]))+'\n')
        out=pns['_validate_native'](run,raw)
        check('original_projection_validation_body_fake_archive_pass',out['messages']==visible and out['proof']['projection_records']==0)
        bad=copy.deepcopy(raw);bad['config']['model']['set_cache_control']='default_end';rejects('nonneutral_projection_rejected',lambda:pns['_validate_native'](run,bad))
        (run/'context_requests.jsonl').write_text(json.dumps(dict(request_kind='agent',messages=[dict(role='system',content='wrong')]))+'\n');rejects('altered_system_task_projection_rejected',lambda:pns['_validate_native'](run,raw))
    with tempfile.TemporaryDirectory(dir=r.LAB/'experiments',prefix='cpu-recovery-proof-') as temporary:
        run=Path(temporary);raw=dict(info=dict(config=dict(model=dict(set_cache_control=None))),messages=messages)
        (run/'trajectory.json').write_text(json.dumps(raw));context=[dict(request_kind='agent',messages=visible[:2]) for _ in range(21)]
        (run/'context_requests.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in context))
        out,proof=projection.validate_projection_receipts(run,raw)
        check('complete_fake21_context_archive_source_projection_pass',out==visible and proof['actual_trajectory_configuration_location']=='info.config')
        bad=copy.deepcopy(context);bad[0]['request_kind']='summary';(run/'context_requests.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in bad));rejects('summary_population_outside_recovery_rejected',lambda:projection.validate_projection_receipts(run,raw))
        (run/'context_requests.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in context));(run/'context_events.jsonl').write_text('{}\n');rejects('summary_events_cannot_be_dropped',lambda:projection.validate_projection_receipts(run,raw))
    source=r.ADAPTERS/'fresh_grounded_K6_group_entry_v1.py'
    canonical=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='validate_episode')
    fixed=copy.deepcopy(canonical)
    indices=[i for i,n in enumerate(fixed.body) if isinstance(n,ast.Assign) and ast.unparse(n).startswith('prepare = FunctionType(')]
    check('one_original_canonical_prepare_boundary',len(indices)==1)
    fixed.body.insert(indices[0]+1,ast.parse('prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__').body[0])
    removed=fixed.body.pop(indices[0]+1)
    check('kwdefaults_fix_inverse_original_validation_AST_exact',ast.dump(fixed,include_attributes=False)==ast.dump(canonical,include_attributes=False))
    # All represented chronology math is original. Restore only lost keyword defaults.
    namespace=dict(json=json,math=__import__('math'),hashlib=hashlib,MODEL='m');r.frozen_functions(r.ADAPTERS/'prepare_qat_rollouts.py',['_check_chunk_request','_finish_incremental','segments_from_capture'],namespace)
    original_fn=namespace['segments_from_capture'];clone=FunctionType(original_fn.__code__,namespace)
    opts=dict(summary_checkpoint='s',input_cap=32768,output_cap=2048,context=32768,detail_out={},trajectory_messages=visible)
    rejects('missing_kwdefaults_original_TypeError_reproduced',lambda:clone([],[],[],'c',**opts));clone.__kwdefaults__=original_fn.__kwdefaults__
    call=dict(segment_index=0,prompt_token_ids=[1,2],completion_token_ids=[3,4],selected_logprobs=[-.2,-.3])
    request=dict(request_kind='agent',segment_index=0,input_token_ids=[1,2])
    check('kwdefaults_only_repair_code_identity_and_exact_masks',clone.__code__ is original_fn.__code__ and clone([request],[call],[],'c',**opts)==original_fn([request],[call],[],'c',**opts)==[dict(input_ids=[1,2,3,4],action_mask=[False,False,True,True],old_logprobs=[None,None,-.2,-.3],resum_segment_index=0)])
    rejects('chronology_negative_preserved',lambda:clone([], [call], [],'c',**opts))
    rejects('prompt_mismatch_negative_preserved',lambda:clone([dict(request, input_token_ids=[9])],[call],[],'c',**opts))
    rejects('token_ceiling_negative_preserved',lambda:clone([request],[call],[],'c',**dict(opts,output_cap=1)))
    check('no_framework_GPU_service_or_actual_payload_execution',not any(n in sys.modules for n in r.FORBIDDEN))
    result=dict(schema='grpo31_genuine_archived_CPU_recovery_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),source_path=str(r.__file__),source_sha256=r.sha(r.__file__),seams=seams,
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,service_calls=0,actual_density_payloads_read=0),
        limits='Synthetic gates/pure hosted projection/chronology and unchanged native-density loop source proof. Full synthetic archive/launch/source gate uses fake contents with protected preparation metadata; no actual9821 density assessment. Original remaining affinity/numeric gates are reused unchanged.')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),resources=result['resources'])))


if __name__=='__main__':main()
