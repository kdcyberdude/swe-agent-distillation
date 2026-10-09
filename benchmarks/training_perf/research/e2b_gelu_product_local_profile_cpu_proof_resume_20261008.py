"""Source inverse and scalar scope forwarding checks; no actual model imports."""
import ast
from collections import Counter
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    import e2b_gelu_product_local_profile_resume_20261008 as worker
    import e2b_pointer_profile_v2_resume_20261008 as helper
    baseline=json.loads((HERE/'e2b-gelu-product-sft-resume-20261008-native-preparation-v1.json').read_text());checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    def digest(fn):return hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest()
    executed={}
    for kind,key in [('compact','compact_wrapper'),('pointer','pointer_wrapper')]:
        tree=ast.parse(Path(baseline[key]).read_text());original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        function,seams=worker.fork_main(tree,kind);executed[kind]=digest(function);inverse=copy.deepcopy(function);count=0
        for node in ast.walk(inverse):
            if isinstance(node,ast.Compare) and ast.unparse(node)=="os.environ.get('WORLD_SIZE') != '1'":node.comparators[0].value='6';count+=1
        check(kind+'_only_one_world_guard_changed',count==1 and seams==['WORLD_SIZE_guard_6_to_1']
            and ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False))
    source=Path(baseline['sft_worker']).read_text();expected,_=worker.fork_main(ast.parse(source),'sft')
    fn,seams=worker.sft_main_fork(source);executed['sft']=digest(fn);inverse=copy.deepcopy(fn);counts=Counter()
    for index,node in reversed(list(enumerate(inverse.body))):
        if isinstance(node,ast.For) and ast.unparse(node.iter)=='range(args.repeats + 1)':
            for i,statement in reversed(list(enumerate(node.body))):
                text=ast.unparse(statement)
                if isinstance(statement,ast.Assign) and text.startswith('_profile_annotations = '):del node.body[i];counts['annotation_install']+=1
                if isinstance(statement,ast.If) and text.startswith('if profiled:\n    _export_profile_annotations('):del node.body[i];counts['annotation_export']+=1
                if isinstance(statement,ast.If) and text.startswith('if profiled:\n    prof.export_chrome_trace('):
                    statement.body.extend(ast.parse(helper.DIAGNOSTIC_TABLE.strip()).body);counts['table_restore']+=1
    for node in ast.walk(inverse):
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='torch.profiler.profile':
            removed=[k for k in node.keywords if k.arg=='with_stack'];check('stack_collection_disabled',len(removed)==1 and removed[0].value.value is False)
            node.keywords=[k for k in node.keywords if k.arg!='with_stack'];counts['stack_flag']+=1
    check('profile_seams_once_each',counts==dict(annotation_install=1,annotation_export=1,table_restore=1,stack_flag=1))
    check('all_SFT_math_checkpoint_batch_loss_statements_unchanged',ast.dump(inverse,include_attributes=False)==ast.dump(expected,include_attributes=False))
    check('six_B1_examples_no_fixture_selection_seam',"for ids, positions in tensors:" in ast.unparse(fn)
        and "loss = -logprobs.sum() * world / data['global_target_tokens']" in ast.unparse(fn)
        and 'rank::world' in source)
    tree=ast.parse(Path(worker.__file__).read_text());local=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='local_load')
    forwarded=[];scopes=[];gate=SimpleNamespace(shape=(1,32,6144));up=object();ctx=object();incoming=SimpleNamespace(shape=(1,32,12288))
    def original_forward(g,u):forwarded.append(('forward',g,u));return (g,u)
    def original_backward(c,i):forwarded.append(('backward',c,i));return (c,i)
    class Product:backward=staticmethod(original_backward)
    module=SimpleNamespace(forward=original_forward,GELUProduct=Product)
    class Scope:
        def __init__(self,label):self.label=label
        def __enter__(self):scopes.append(self.label)
        def __exit__(self,*args):return False
    plan=dict(gelu_kernel='kernel',compact_wrapper='compact',pointer_wrapper='pointer',sft_worker='sft',
        gelu_entry='gelu',norm_entry='norm',composition_entry='composition')
    ns=dict(worker.__dict__,load=lambda path,name:module,plan=plan,delegations=Counter(),forks={},restores=[],
        active=False,torch=SimpleNamespace(profiler=SimpleNamespace(record_function=Scope)),observed_calls=Counter())
    exec(compile(ast.Module(body=[local],type_ignores=[]),str(worker.__file__), 'exec'),ns)
    ns['local_load']('kernel','fake');check('inactive_scope_forwarding_exact',module.forward(gate,up)==(gate,up) and module.GELUProduct.backward(ctx,incoming)==(ctx,incoming) and not scopes)
    ns['active']=True
    check('active_scope_forwarding_exact',module.forward(gate,up)==(gate,up) and module.GELUProduct.backward(ctx,incoming)==(ctx,incoming))
    check('named_narrow_wide_scopes_and_counts',scopes==['E2B/GELU/custom_forward/6144','E2B/GELU/custom_backward/12288']
        and ns['observed_calls']==dict(custom_forward_6144=1,custom_backward_12288=1))
    check('original_native_functions_called_once_per_invocation',len(forwarded)==4 and forwarded==[('forward',gate,up),('backward',ctx,incoming)]*2)
    for item,forward,backward in ns['restores']:item.forward=forward;item.GELUProduct.backward=staticmethod(backward)
    check('custom_methods_restored_exact',module.forward is original_forward and module.GELUProduct.backward is original_backward)
    run=subprocess.run(['/usr/bin/python3',str(worker.__file__)],capture_output=True,text=True,check=True,timeout=5)
    check('default_off_no_framework_GPU_payload',json.loads(run.stdout)==dict(status='DEFAULT_OFF',GPU_calls=0,framework_imports=0,payload_reads=0))
    check('no_framework_imports',not any(n in sys.modules for n in ('torch','numpy','transformers','triton')))
    report=dict(schema='e2b_gelu_product_local_profile_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        created_utc=datetime.now(timezone.utc).isoformat(),worker=dict(path=str(Path(worker.__file__)),sha256=worker.sha(worker.__file__)),
        executed_main_AST_sha256=executed,proof_source=dict(path=str(Path(__file__).resolve()),sha256=worker.sha(__file__)),
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,framework_imports=0,actual_model_fixture_payload_reads=0,
        scope='Source inverse proves original arithmetic/SAC/batches/global loss formula retained with explicit world1 admission. Scalar scope wrappers forward exact incoming objects; no duplicate numerical or sixrank gradient/quality proof. Profile shapes/stacks disabled to avoid profiler-held tensor references across six sequential microbatches.')
    target=HERE/'e2b-gelu-product-local-profile-resume-20261008-cpu-proof-v1.json'
    with target.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
