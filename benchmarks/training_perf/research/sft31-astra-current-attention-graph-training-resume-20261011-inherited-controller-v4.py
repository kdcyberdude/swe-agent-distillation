"""Default-off native lease/controller continuation for capture V2, one arm/job."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import signal

HERE=Path(__file__).resolve().parent
ENTRY=Path(__file__).resolve()
PREFIX='sft31-astra-reverse-prefetch-resume-20261011-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def definition(source,name):
    return ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name))

def exact_change(source,changes):
    changed=source
    for before,after in changes:
        if changed.count(before)!=1 or after in changed:raise ValueError('Exact numerical controller seam: '+before)
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    if inverse!=source:raise ValueError('Whole original controller inverse')
    return changed

def verify_captures(active, plan, arm, base):
    observer = load(HERE/(PREFIX+'observer-v1.py'), 'exact_first_local_postcheck')
    observer.verify(active, plan, arm, base.worker)


def compose(arm,plan,earned,base,worker):
    raw=base._source if hasattr(base,'_source') else base.source
    verifier=definition(raw,'verify_combined')
    verifier=exact_change(verifier,(("n == 6 if plan['sustained_runtime']['mode'] == 'integration'",
        "n == 1 if plan['sustained_runtime']['mode'] == 'integration'"),))
    worker.require_reverse(plan)
    native_worker = SimpleNamespace(**vars(base.worker))
    native_worker.counts = lambda n: worker.reverse_counts(base.worker.counts(n))
    namespace={**vars(base),'worker':native_worker}
    verifier=exact_change(verifier, (
        ("and record['forward_only'] and record['cap_bytes_per_rank'] == worker.CAP,",
         "and record['forward_only'] is False and record['backward_prefetch'] is True and record['cap_bytes_per_rank'] == worker.CAP,"),
        ("== 2 * c['raw_gathers'] + n + 1",
         "== 2 * c['raw_gathers'] + 2 * (n + 1)"),
        ("and protocol['FSDP_Work_waits_started'] == protocol['FSDP_Work_waits_returned']",
         "and protocol['reverse_first_backward_started'] == protocol['reverse_first_backward_returned'] == 2\n                and protocol['FSDP_Work_waits_started'] == protocol['FSDP_Work_waits_returned']")))
    seams={}
    if arm=='candidate':
        selected=definition(base.accounting_source,'selected_lengths')
        selected=exact_change(selected,(("len(report['rows'])==7","len(report['rows'])==2"),))
        cache=definition(base._cache._v3_source,'verify_cache')
        cache=exact_change(cache,(("n==6 and plan['expected_cache_counts']==worker.cache_counts(n)",
            "n==1 and plan['expected_cache_counts']==worker.cache_counts(6) and plan['numerical_capture']['contract']['productive_updates']==1"),))
        exec(compile(selected+'\n'+cache,str(ENTRY)+':native_selected_lengths_cache_endpoint_inverse','exec'),namespace)
        seams.update(selected_lengths=selected,verify_cache=cache)
    exec(compile(verifier,str(ENTRY)+':native_complete_one_Adam_verifier','exec'),namespace)
    native_verify=namespace['verify_combined']
    def verify(active,current):
        native_verify(active,current)
        result=base.worker.read(active/'result.json')
        base.worker.require(result['numerical_capture_only'] is True and result['capture_timing_excluded_from_performance'] is True
            and result['measured_loop']['profiling_diagnostic'] is True
            and result['measured_loop']['throughput_comparable'] is False,'Instrumented capture timing never promoted')
        verify_captures(active,current,arm,base)
    source=base.controller_source(earned)
    old_worker=Path(base.worker.ENTRY).name
    before="and not (active/'quality.json').exists() and (active/'adapters.full.safetensors').exists()"
    after="and not (active/'quality.json').exists() and all((active/f'rank{i}.reverse.json').exists() for i in range(6))"
    source=exact_change(source,((old_worker,worker.ENTRY.name),(before,after),
        ('P2P_FUSED_PACK_COMBINED_CONTINUOUS_COMPLETED_ALL_QUALIFICATION_HELD','REVERSE_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'),
        ("'performance_promotion':False", "'performance_promotion':False,'numerical_capture_only':True,'capture_timing_excluded_from_performance':True")))
    # Reuse the original global helper dictionary; evaluate only its pure construction.
    run_node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    scope_node=next(n for n in run_node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='scope' for t in n.targets))
    scope=eval(compile(ast.Expression(scope_node.value),str(ENTRY)+':native_scope_constructor','eval'),vars(base))
    scope.update(__file__=str(ENTRY),PREP=worker.PREP,AP=worker.APS[arm],
        admission=lambda path:worker.admission(path)[1],verify_combined=verify)
    exec(compile(source,str(ENTRY)+':whole_native_controller_capture_inverse','exec'),scope)
    return scope['controller'],dict(controller=source,verifier=verifier,**seams)

def run(plan_path,output):
    worker=load(HERE/(PREFIX+'worker-v1.py'),'root_exact_numerical_capture_binding')
    prep=worker.metadata(worker.PREP)
    arm,plan,earned,_=worker.admission(plan_path,prep)
    ref=prep['arms'][arm]['controller']
    worker.require(worker.sha(ref['path'])==ref['sha256'] and Path(ref['path']).stat().st_size==ref['bytes'],
        'Exact unchanged native controller provider')
    base=load(ref['path'],'numerical_private_native_controller_'+arm)
    controller,_=compose(arm,plan,earned,base,worker)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded numerical one-Adam controller')))
    signal.alarm(plan['budget']['controller_seconds'])
    try:controller(output)
    finally:signal.alarm(0)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_calls":0}');return
    worker=load(HERE/(PREFIX+'worker-v1.py'),'numerical_controller_entry_binding')
    worker.require(args.plan in worker.APS.values() and args.output and args.output.is_absolute(),
        'Exact canonical numerical controller entry before providers')
    run(args.plan,args.output)

if __name__=='__main__':main()
