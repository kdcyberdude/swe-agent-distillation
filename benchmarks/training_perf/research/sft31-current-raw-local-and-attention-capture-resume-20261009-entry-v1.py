"""Held original update1 diagnostic pair; local gradients and native attention inputs."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-local-and-attention-capture-resume-20261009-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE/(PREFIX+"preparation-v1.json"), HERE/(PREFIX+"admitted-plan-v1.json")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load(HERE/"sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py", "frozen_original6_capture_routes")
ROOT, require, read, sha, write, routed = prior.ROOT, prior.require, prior.read, prior.sha, prior.write, prior.routed
DIAGNOSTICS = []


def training_source(source, mode):
    current = prior.training_source(source, mode)
    before = '        if quality_fixture and repetition == 1:\n'
    install = '        if repetition == 1:\n            _diagnostic_install(policy, parameters, parameter_names, rank, args.output, repetition, batch_index, schedule.hashes[batch_index], adapter_digest(), data["global_target_tokens"])\n'
    return routed(current, ((before, install+before),
        ('"diagnostic_timing": bool((args.profile and args.profile_repetition > 0) or (args.capture_attention and args.capture_repetition > 0)),', '"diagnostic_timing": True,')))


def route_main_source(source):
    current = prior.route_main_source(source)
    before = "    namespace['_raw_training_ready']=_raw_training_ready"
    return routed(current, ((before, before+"\n    namespace['_diagnostic_install']=_diagnostic_install"),
        ("TimeoutError('Declared600s held raw-resident rank')", "TimeoutError('Declared150s complete diagnostic rank')"),
        ("    signal.alarm(600)\n", "    # Whole150s alarm was installed before admission.\n")))


def raw_outer_source(source):
    current = prior.raw_outer_source(source)
    before = "    globals_['_raw_training_ready']=_raw_training_ready"
    return routed(current, ((before, before+"\n    globals_['_diagnostic_install']=_diagnostic_install"),
        ("'ENDPOINTS':{'control':6,'candidate':6}", "'ENDPOINTS':{'control':1,'candidate':1}")))


def admission(path):
    require(Path(path).resolve()==AP, "Exact held update1 diagnostic admission")
    prep, plan = read(PREP), read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True, "Explicit root diagnostic admission")
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')), "Protected diagnostic scope and resource limits")
    root=plan['root_source_admission'];require(sha(root['path'])==root['sha256'], "Exact independent root review")
    proof=root['capture_source_proof'];require(sha(proof['path'])==proof['sha256'] and read(proof['path'])['status']=='PASS_COMBINED_DIAGNOSTIC_SOURCE_NAMESPACE_CONTRACT', "Combined source/namespace proof required")
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256'],proof['path']:proof['sha256']}, "Exact combined source closure")
    for p,digest in plan['source_sha256'].items():require(sha(p)==digest, "Frozen diagnostic source: "+p)
    require(sha(prior.AP)==prep['original6_AP']['sha256'], "Frozen original6 admission")
    original=prior.admission(prior.AP)
    expected={}
    for arm in ('control','candidate'):
        argv=list(original['worker_arguments_by_arm'][arm]);argv[argv.index('--repeats')+1]='1';expected[arm]=argv
    require(plan['worker_arguments_by_arm']==expected and plan['endpoint_updates']=={'control':1,'candidate':1} and plan['phase']=='training' and plan['diagnostic_only'] is True, "Only original warmup/reset/update1, unchanged storage/objective/Adam")
    require(plan['budget']==dict(original['budget'],worker_seconds=150,queue_seconds=360) and plan['resource_proposal']==dict(original['resource_proposal'],whole_child_seconds=180,rank_alarm_seconds=150,controller_seconds=330,queue_hard_seconds=360,artifact_cap_GiB=3), "Bounded diagnostic original memory/allocation")
    decision=plan['failed_terminal_pilot'];require(sha(decision['path'])==decision['sha256'] and read(decision['path'])['status']=='PILOT_POINT_NONINFERIORITY_FAILED', "Retain failed pilot; no quality inheritance")
    return plan


def diagnostic_install(policy, parameters, parameter_names, rank, output, repetition, batch_index, batch_sha, initial_sha, target_tokens):
    require(prior.ACTIVE and not DIAGNOSTICS and repetition==1 and batch_index==0 and target_tokens==417 and len(parameters)==len(parameter_names)==220, "One original productive update capture after reset")
    plan,mode=prior.ACTIVE['plan'],prior.ACTIVE['mode']
    for key in ('local_gradient_capture','native_attention_capture'):
        path=Path(plan[key]['path']);require(sha(path)==plan[key]['sha256'], "Capture plugin pin")
        plugin=load(path,'admitted_'+key)
        scope=plugin.install(policy,output,rank,mode,root_admitted=True)
        DIAGNOSTICS.append((key, scope))
        scope.set_step(repetition,batch_index,batch_sha,initial_sha,target_tokens)


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    require(not DIAGNOSTICS, "No existing diagnostic hooks")
    completed=False
    with prior.raw_route_context(native,output,rank,mode,plan):
        try:
            yield
            completed=True
        finally:
            scopes=list(reversed(DIAGNOSTICS));DIAGNOSTICS.clear()
            errors=[];records=[]
            for key, scope in scopes:
                try:
                    result=scope.finish(completed)
                    if key=='local_gradient_capture':
                        restored=scope.closed and scope.group_module.foreach_reduce is scope.original
                    elif mode=='candidate':
                        restored=result['attention_capture_disabled'] is True
                    else:
                        native=sys.modules['gemma_tiled_efficient_training_v8']
                        registry=sys.modules['transformers.modeling_utils'].ALL_ATTENTION_FUNCTIONS
                        restored=registry.get_interface(native.NAME, None) is native.tiled_attention_forward
                    require(restored, 'Actual capture observer restoration: '+key)
                    records.append({'plugin':key,'observer_restored':True,'finish_result':result})
                except BaseException as error:errors.append(repr(error))
            try:
                write(output/f'diagnostic-hook-cleanup-rank{rank}.json',{'rank':rank,'mode':mode,'completed_original_update_export':completed,'observers':records,'cleanup_errors':errors,'all_observers_restored':not errors and len(records)==2,'no_qualification_or_promotion':True})
            except OSError:
                if completed:raise
            if errors:
                if completed:raise RuntimeError('Diagnostic hook cleanup/fixture contracts: '+repr(errors))


def queued_leases(output, plan, plan_path, mode):
    scope={**vars(prior.original),**globals()}
    exec(compile(inspect.getsource(prior.original.queued_leases),str(ENTRY)+':unchanged_leases','exec'),scope)
    return scope['queued_leases'](output,plan,plan_path,mode)


def run(mode, output):
    require(mode in ('control','candidate'), "Explicit diagnostic arm")
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Declared150s complete diagnostic rank')));signal.alarm(150)
    try:
        scope={**vars(prior),**globals(),'_diagnostic_install':diagnostic_install}
        exec(compile(inspect.getsource(prior.run),str(ENTRY)+':original_runtime_namespace','exec'),scope)
        scope['run'](mode,output)
    except BaseException as error:
        try:
            write(output/f"diagnostic-capture-failure-rank{os.environ.get('LOCAL_RANK','unknown')}.json",{'completed':False,'error':repr(error),'scope':'First-update local-gradient/attention fixture diagnostic; no performance or quality claim'})
        except OSError:pass
        raise
    finally:signal.alarm(0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--mode',choices=('control','candidate'));parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.mode and args.output, "Exact held diagnostic command");run(args.mode,args.output)


if __name__=='__main__':main()
