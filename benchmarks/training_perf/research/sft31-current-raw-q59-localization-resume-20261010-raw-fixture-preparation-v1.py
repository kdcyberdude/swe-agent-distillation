"""Default-off raw-only original update1 counterpart; earned native fixture reused."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-raw-q59-localization-resume-20261010-'
ENTRY=Path(__file__).resolve()
PREP,AP=HERE/(PREFIX+'raw-fixture-preparation-v1.json'),HERE/(PREFIX+'raw-fixture-admitted-plan-v1.json')
PRIOR_ENTRY=HERE/'sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py'
PRIOR_CONTROLLER=HERE/'sft31-current-raw-resident-original6-training-resume-20261009-controller-v1.py'
prior=old=None
DIAGNOSTICS=[]

def require(ok,message):
    if not ok:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def bindings():
    global prior,old
    if prior is None:
        if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
        prior=load(PRIOR_ENTRY,'frozen_original6_q59_routes')
        old=load(PRIOR_CONTROLLER,'frozen_original6_q59_controller')

def routed(source,seams):
    for before,after in seams:
        require(source.count(before)==1,'One exact source seam: '+before)
        source=source.replace(before,after,1)
    return source

def training_source(source,mode):
    bindings();require(mode=='candidate','Raw counterpart only; no native repeat')
    before='        if quality_fixture and repetition == 1:\n'
    install='        if repetition == 1:\n            _diagnostic_install(policy, parameters, parameter_names, rank, args.output, repetition, batch_index, schedule.hashes[batch_index], adapter_digest(), data["global_target_tokens"])\n'
    return routed(prior.training_source(source,mode),((before,install+before),
        ('"diagnostic_timing": bool((args.profile and args.profile_repetition > 0) or (args.capture_attention and args.capture_repetition > 0)),','"diagnostic_timing": True,')))

def route_main_source(source):
    bindings();before="    namespace['_raw_training_ready']=_raw_training_ready"
    return routed(prior.route_main_source(source),((before,before+"\n    namespace['_diagnostic_install']=_diagnostic_install"),
        ("TimeoutError('Declared600s held raw-resident rank')","TimeoutError('Declared150s complete diagnostic rank')"),
        ('    signal.alarm(600)\n','    # Whole150s alarm was installed before admission.\n')))

def raw_outer_source(source):
    bindings();before="    globals_['_raw_training_ready']=_raw_training_ready"
    return routed(prior.raw_outer_source(source),((before,before+"\n    globals_['_diagnostic_install']=_diagnostic_install"),
        ("'ENDPOINTS':{'control':6,'candidate':6}","'ENDPOINTS':{'candidate':1}")))

def admission(path):
    bindings();require(Path(path).resolve()==AP,'Exact raw-only counterpart fixture AP')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit root raw counterpart admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')),'Protected raw counterpart/objective/caps')
    review=plan['root_source_admission'];require(sha(review['path'])==review['sha256'],'Exact independent root source review')
    result=read(review['path'])
    require(result['source_review_passed'] is True and result['reviewed_source_sha256'][str(ENTRY)]==sha(ENTRY)
            and result['actual_CUDA_fixture_eligible'] is False,'Independent source approval; CUDA eligibility remains a runtime gate')
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256']},'Exact raw counterpart source/review/dependency closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen raw counterpart source: '+path)
    require(sha(prior.AP)==prep['original6_AP']['sha256'],'Frozen baseline admission')
    original=prior.admission(prior.AP)
    argv=list(original['worker_arguments_by_arm']['candidate']);argv[argv.index('--repeats')+1]='1'
    require(plan['worker_arguments_by_arm']=={'candidate':argv} and plan['endpoint_updates']=={'candidate':1}
            and plan['phase']=='training' and plan['diagnostic_only'] is True,'Original raw warmup/reset/one genuine Adam update')
    require(plan['GPU_UUIDs']==original['GPU_UUIDs'] and plan['checkpoint_identity']==original['checkpoint_identity']
            and plan['current_qualified_control']==original['current_qualified_control'],'Same actual baseline/checkpoint/fullsix allocation')
    require(plan['budget']==dict(original['budget'],worker_seconds=150,queue_seconds=240)
            and plan['resource_proposal']==dict(original['resource_proposal'],whole_child_seconds=180,rank_alarm_seconds=150,
                controller_seconds=210,queue_hard_seconds=240,artifact_cap_GiB=1.5,
                ordering='Single raw candidate counterpart; earned native fixture reused, no performance comparison.'),'Original accepted memory/board caps and bounded fixture duration')
    cpu=read(plan['checkpoint_CPU_proof']['path'])
    require(cpu['status']=='TINY_CPU_CHECKPOINT_CONTRACT_PASS_FULL_CUDA_INSTALL_HELD' and cpu['full_fixture_eligible'] is False
            and all(cpu['exact_output_and_gradients'].values()),'Limited CPU checkpoint proof; no install-gate bypass')
    validate_common_input_dependency(plan)
    return plan

def validate_common_input_dependency(plan):
    dependency=plan['common_input_dependency']
    records={}
    for key,ref in dependency.items():
        require(sha(ref['path'])==ref['sha256'],'Exact earned common-input/native dependency: '+key)
        records[key]=read(ref['path'])
    receipt,operation=records['receipt'],records['operation']
    require(receipt['label']=='sft31_current_native_raw_common_input_VJP_resume_20261010_v2'
            and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'],
            'Actual closed common-input GPU3 prerequisite')
    require(operation['status']=='COMMON_INPUT_REPRESENTATION_AND_VJP_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD'
            and operation['paired_replay_diagnostic_passed'] is True and operation['captured_native_replay_passed'] is True
            and operation['owned_allocator_cleanup_pass'] is True and operation['flags_restored'] is True
            and not operation['secondary_cleanup_errors'] and operation['full_VJP_calls']==16,
            'Earned exact representation/paired/repeat/captured replay and lifecycle prerequisite')
    require(len(operation['cases'])==2 and all(case['full_W_byte_equal'] and case['raw_W_SHA256']==case['retained_W_SHA256']
            and len(case['chunks'])==2 and all(chunk[key]['passed'] for chunk in case['chunks']
                for key in ('native_repeat','raw_repeat','same_input_paired','captured_native_replay'))
            for case in operation['cases']),'Both fullW witnesses/four original chunks pass existing strict gates')
    native=records['native_closed_readout']
    require(native['status']=='CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE' and all(native['gates'].values())
            and native['controller_AP']['sha256']==dependency['native_AP']['sha256']
            and native['metadata']['sha256']==dependency['native_metadata']['sha256']
            and native['outer_receipt']['sha256']==dependency['native_receipt']['sha256'],
            'Reuse actual earned native fixture/source/leases/commoninitial220 only; no native rerun')

def failure(error):return {'type':type(error).__name__,'error':repr(error),'traceback_with_context':''.join(traceback.format_exception(type(error),error,error.__traceback__))}
def private_installer(plugin):
    source=inspect.getsource(plugin.install)
    before="    except BaseException:\n        if hasattr(scope,'patched'):scope.finish(False)\n        raise\n"
    after="    except BaseException:\n        if hasattr(scope,'patched'):\n            try:scope.finish(False)\n            except BaseException as secondary:\n                _rollback_errors.append(_failure(secondary))\n                _failed_scopes.append(scope)\n        raise\n"
    require(source.count(before)==1,'Exact frozen installer rollback seam')
    changed=source.replace(before,after,1)
    require(changed.replace(after,before,1)==source,'Whole frozen installer inverse')
    rollback_errors,failed_scopes=[],[]
    namespace={**vars(plugin),'_rollback_errors':rollback_errors,'_failed_scopes':failed_scopes,'_failure':failure}
    exec(compile(changed,str(ENTRY)+':private_guarded_original_installer','exec'),namespace)
    return namespace['install'],rollback_errors,failed_scopes

def diagnostic_install(policy,parameters,parameter_names,rank,output,repetition,batch_index,batch_sha,initial_sha,target_tokens):
    require(prior.ACTIVE and prior.ACTIVE['mode']=='candidate' and not DIAGNOSTICS and repetition==1 and batch_index==0
            and target_tokens==417 and len(parameters)==len(parameter_names)==220,'Original first update after reset/commoninitial220')
    ref=prior.ACTIVE['plan']['q59_capture'];require(sha(ref['path'])==ref['sha256'],'Frozen observer pin')
    plugin=load(ref['path'],'admitted_frozen_raw_q59_observer')
    install,rollback_errors,failed_scopes=private_installer(plugin)
    try:
        scope=install(policy,output,rank,'candidate',root_admitted=True)
        DIAGNOSTICS.append(scope)
        scope.set_step(repetition,batch_index,batch_sha,initial_sha,target_tokens)
    except BaseException as error:
        DIAGNOSTICS.extend(scope for scope in failed_scopes if scope not in DIAGNOSTICS)
        try:write(output/f'q59-install-failure-rank{rank}.json',{'rank':rank,'completed':False,'primary_exception':failure(error),
                  'constructor_rollback_errors':rollback_errors})
        except OSError:pass
        raise

@contextmanager
def raw_route_context(native,output,rank,mode,plan):
    require(mode=='candidate' and not DIAGNOSTICS,'One raw-only counterpart diagnostic scope')
    with prior.raw_route_context(native,output,rank,mode,plan):
        completed=False;primary=None
        try:
            yield
            completed=True
        except BaseException as error:
            primary=error
            try:write(output/f'q59-primary-failure-rank{rank}.json',{'completed':False,'primary_exception_chain':failure(error)})
            except OSError:pass
            raise
        finally:
            scopes=list(reversed(DIAGNOSTICS));DIAGNOSTICS.clear();results=[];errors=[]
            for scope in scopes:
                try:
                    value=scope.finish(completed)
                    require(value['observers_restored'] is True,'Actual original observer restoration')
                    results.append(value)
                except BaseException as error:errors.append(failure(error))
            record={'rank':rank,'mode':mode,'completed_original_update_export':completed,'observers':results,'cleanup_errors':errors,
                    'all_observers_restored':not errors and len(results)==1,'primary_failure_retained':primary is not None,'no_qualification_or_promotion':True}
            try:write(output/f'q59-hook-cleanup-rank{rank}.json',record)
            except BaseException as error:
                errors.append(failure(error))
            if errors and primary is None:raise RuntimeError('Raw q59 observer cleanup failed: '+repr(errors))

def queued_leases(output,plan,plan_path,mode):
    scope={**vars(prior.original),**globals()}
    exec(compile(inspect.getsource(prior.original.queued_leases),str(ENTRY)+':unchanged_ancestor_leases','exec'),scope)
    return scope['queued_leases'](output,plan,plan_path,mode)

def rank_run(output):
    try:
        bindings();scope={**vars(prior),**globals(),'_diagnostic_install':diagnostic_install}
        exec(compile(inspect.getsource(prior.run),str(ENTRY)+':unchanged_original_rank_route','exec'),scope)
        scope['run']('candidate',output)
    except BaseException as error:
        try:write(output/f'q59-capture-failure-rank{os.environ.get("LOCAL_RANK","unknown")}.json',{'completed':False,'failure_chain':failure(error),'scope':'Instrumented fixture only; no numerical/quality/performance claim'})
        except OSError:pass
        raise

CONTROLLER_SEAMS=(
    ("for mode in ('candidate','control'):","for mode in ('candidate',):"),
    ("'order':['candidate','control'],'both_checkpoint_residency_verified':True","'order':['candidate'],'candidate_checkpoint_residency_verified':True"),
    ("'both_row_only_initializer':True","'candidate_row_only_initializer':True"),
    ("'CPU_layout_reuse_control_only':True,'grouped_forward_reuse_both_arms':True,'raw_resident_candidate_only':True","'CPU_layout_reuse_candidate':False,'grouped_forward_reuse_candidate':True,'raw_resident_candidate_in_this_job':True"),
    ("job['diagnostic_timing'] is False","job['diagnostic_timing'] is True"),
    ("job['timeout_seconds']==1440","job['timeout_seconds']==240"),
    ('sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py',ENTRY.name),
    ('time.monotonic()-start<=630 and time.monotonic()-began<=1380','time.monotonic()-start<=180 and time.monotonic()-began<=210'),
    ("sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=2*2**30,'Bounded2GiB retained pair artifacts'","sum(p.stat().st_size for p in outer.rglob('*') if p.is_file())<=1536*2**20,'Bounded1.5GiB complete queued fixture artifacts'"),
    ("            require(process.returncode==0,'Original six-update child failed: '+mode)","            require(sum(p.stat().st_size for p in outer.rglob('*') if p.is_file())<=1536*2**20,'Final1.5GiB complete queued fixture artifacts')\n            require(process.returncode==0,'Original six-update child failed: '+mode)"),
    ('RAW_ORIGINAL6_PAIR_COMPLETED_PENDING_FRESH_CPU_GRADIENT_QUALITY_PERFORMANCE_QUALIFICATION','RAW_Q59_Q58_UPDATE1_COUNTERPART_CAPTURE_CLOSED_PENDING_PAIRED_METADATA_READOUT'),
    ("'same_six_update_schedule':True","'same_original_warmup_reset_update1_schedule':True"),
    ('Control uses the current qualified grouped-output plus240CPU-layout route; candidate uses identical grouped output and original BF16 input VJP with raw frozen ownership. Both run the unchanged warmup and six-update Adam trajectory. Init fit does not prove training fit. Fresh source/local gradient/trajectory/state/quality and host-isolation qualification required; no inherited raw-candidate pilot, hardware-limit or sustained-speed claim.',
     'Raw-only original warmup/reset/update1 counterpart with immutable410 raw owner,zero native dense FSDP registrations,220LoRA and identical grouped reuse; no CPU240 layouts for candidate. Earned native fixture reused after exact common-input W/VJP replay. Observe actual rank3 layers59/58 X/h/gO_B and original frozen-input VJP without changed arithmetic. Actual raw install/checkpoint/finite/source/lease/cleanup required. No numerical,pilot,performance or hardware-limit qualification.'),
)

def controller_source():bindings();return routed(old.controller_source(),CONTROLLER_SEAMS)
def controller_run(output):
    bindings();scope={**vars(old.grouped.original),'__file__':str(ENTRY),'PREP':PREP,'AP':AP,'admission':admission}
    exec(compile(controller_source(),str(ENTRY)+':unchanged_atomic_raw_lifetime_guards','exec'),scope);scope['controller'](output)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--mode',choices=('candidate',));parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output,'Exact raw counterpart fixture command')
    seconds=150 if args.mode else 210
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Declared raw counterpart fixture whole-process deadline')));signal.alarm(seconds)
    try:
        if args.mode:rank_run(args.output)
        else:controller_run(args.output)
    finally:signal.alarm(0)

if __name__=='__main__':main()
