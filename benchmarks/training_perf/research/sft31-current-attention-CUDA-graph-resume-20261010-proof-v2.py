"""Focused CPU cleanup successor proof; reuses frozen21-case source receipt."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import importlib.util

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-attention-CUDA-graph-resume-20261010-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def ref(p):
    b=Path(p).read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def run():
    began=time.monotonic();checks=[]
    def check(ok,name):assert ok,name;checks.append(name)
    prior=load(HERE/(PREFIX+'proof-v1.py'),'frozen_CPU_standins_only')
    old=load(HERE/(PREFIX+'candidate-v1.py'),'retained_rejected_owner')
    candidate=load(HERE/(PREFIX+'candidate-v2.py'),'corrected_owner')
    worker=load(HERE/(PREFIX+'worker-v2.py'),'corrected_worker')
    receipt=json.loads((HERE/(PREFIX+'proof-v1.json')).read_text())
    check(receipt['passed'] and receipt['checks']==21,'reuse frozen21 unaffected cases without replay')
    workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    try:
        primary=ValueError('retained productive primary')
        def failed_join():raise OSError('synthetic stream join failure')
        t,core,inputs,owner=prior.make(old);owner.setup();owner.stream.synchronize=failed_join
        wrong=owner.close(primary=primary)
        check(wrong['graphs_and_static_outputs_released'] and not owner.static and wrong['graph_API_calls']['resets']==2,'REAL frozenV1 unsafe release reproduced after failed join')
        t,core,inputs,owner=prior.make(candidate);owner.setup();owner.stream.synchronize=failed_join
        result=owner.close(primary=primary)
        check(not result['graphs_and_static_outputs_released'] and result['retained_on_failed_join'] and not result['stream_join_completed']
            and result['graph_API_calls']['resets']==0 and bool(owner.static) and bool(owner.outputs) and bool(owner.graphs) and bool(owner.inputs),
            'REAL V2 failed join retains all consumer storage and skips reset')
        check(owner.close(primary=primary) is result,'REAL repeated close retains same failure evidence')
        t2,core2,inputs2,owner2=prior.make(candidate);owner2.setup();t2.fail_reset=True
        result2=owner2.close(primary=primary)
        check(result2['stream_join_completed'] and result2['retained_on_failed_reset'] and not result2['graphs_and_static_outputs_released']
            and bool(owner2.static) and bool(owner2.outputs) and bool(owner2.graphs),'REAL V2 reset failure retains referenced storage')
        # Execute actual run-finally cleanup statements; no kernel/framework stand-in imports.
        tree=ast.parse((HERE/(PREFIX+'worker-v2.py')).read_text())
        runnode=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        outer=next(n for n in runnode.body if isinstance(n,ast.Try))
        graph_cleanup=next(n for n in outer.finalbody if isinstance(n,ast.Try))
        allocator_cleanup=[n for n in outer.finalbody if isinstance(n,ast.Try)][1]
        t.cuda.is_initialized=lambda:True
        ns={**vars(worker), 'owner':owner,'primary':primary,'report':{},'errors':[],
            'retained_failed_storage':False,'torch':t,'old_flags':[False]*5,'initial':0,
            'flags':prior.flags,'restore_flags':prior.restore,'_retained_failed_graph_owners':[]}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[graph_cleanup,allocator_cleanup],type_ignores=[])),'actual_worker_finally_seams','exec'),ns)
        check(ns['retained_failed_storage'] and ns['_retained_failed_graph_owners']==[owner]
            and ns['report']['retained_graph_storage_until_process_exit']
            and ns['report']['owned_allocator_cleanup_pass'] is False
            and 'final_allocator_bytes' not in ns['report'] and bool(ns['errors']),
            'REAL worker retains failed owner and suppresses CUDA allocator-cleanup/zero claim')
        t3,core3,inputs3,owner3=prior.make(candidate);owner3.setup();owner3.operation(replay=False);owner3.operation(replay=True)
        clean=owner3.close(complete=True)
        check(clean['graphs_and_static_outputs_released'] and not clean['retained_on_failed_join'] and not clean['retained_on_failed_reset']
            and clean['graph_API_calls']==dict(captures=2,replays=2,resets=2),'REAL C0 setup/eager/replay/cleanup contract preserved')
        t4,core4,inputs4,owner4=prior.make(candidate);owner4.setup();t4.fail_reset=True
        try:owner4.close()
        except RuntimeError:check(owner4.close_report['graphs_and_static_outputs_released'] is False,'REAL cleanup-only reset failure rejects and retains report')
        else:raise AssertionError('cleanup-only failure accepted')
        # Other owner methods/arithmetic are byte-identical; only init receipt field and close changed.
        def methods(text):
            a=ast.parse(text);cls=next(n for n in a.body if isinstance(n,ast.ClassDef) and n.name=='GraphOwner')
            return {n.name:ast.get_source_segment(text,n) for n in cls.body if isinstance(n,ast.FunctionDef)}
        before=(HERE/(PREFIX+'candidate-v1.py')).read_text();after=(HERE/(PREFIX+'candidate-v2.py')).read_text()
        bm,am=methods(before),methods(after)
        check(all(bm[n]==am[n] for n in bm if n not in ('__init__','close'))
            and am['__init__'].replace('        self.close_report = None\n','')==bm['__init__'], 'exact unchanged warm/capture/replay/copy/arithmetic callbacks')
        w2=(HERE/(PREFIX+'worker-v2.py')).read_text();w1=(HERE/(PREFIX+'worker-v1.py')).read_text()
        seams=[
            ("CANDIDATE=HERE/(PREFIX+'candidate-v1.py')", "CANDIDATE=HERE/(PREFIX+'candidate-v2.py')"),
            ("f'admitted-gpu{card}-v1.json'", "f'admitted-gpu{card}-v2.json'"),
            ("f'prepare-gpu{card}-v1.json'", "f'prepare-gpu{card}-v2.json'"),
            ("CANDIDATE=HERE/(PREFIX+'candidate-v2.py')\n", "CANDIDATE=HERE/(PREFIX+'candidate-v2.py')\n_retained_failed_graph_owners=[]\n"),
            ("    old_flags=initial=None;primary=None\n", "    old_flags=initial=None;primary=None\n    retained_failed_storage=False\n"),
            ("                errors.extend(owner.secondary_errors)\n", "                errors.extend(owner.secondary_errors)\n                if not report['failed_graph_owner']['graphs_and_static_outputs_released']:\n                    _retained_failed_graph_owners.append(owner)\n                    retained_failed_storage=True\n"),
            ("        except BaseException as error:\n            errors.append(dict(stage='graph_owner',type=type(error).__name__,message=str(error)))\n", "        except BaseException as error:\n            errors.append(dict(stage='graph_owner',type=type(error).__name__,message=str(error)))\n            if owner is not None:\n                _retained_failed_graph_owners.append(owner)\n                retained_failed_storage=True\n                report['graph_owner_release_unknown']=True\n"),
            ("            if torch is not None and torch.cuda.is_initialized():\n                torch.cuda.synchronize();torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache()\n                report['final_allocator_bytes']=torch.cuda.memory_allocated()\n                report['owned_allocator_cleanup_pass']=report['final_allocator_bytes']==initial\n", "            if torch is not None and torch.cuda.is_initialized():\n                if retained_failed_storage:\n                    report['allocator_cleanup_skipped_for_retained_storage']=True\n                    report['owned_allocator_cleanup_pass']=False\n                    report['retained_graph_storage_until_process_exit']=True\n                else:\n                    torch.cuda.synchronize();torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache()\n                    report['final_allocator_bytes']=torch.cuda.memory_allocated()\n                    report['owned_allocator_cleanup_pass']=report['final_allocator_bytes']==initial\n"),
        ]
        applied=w1
        for before,after in seams:
            assert applied.count(before)==1;applied=applied.replace(before,after)
        inverse=w2
        for before,after in reversed(seams):
            assert inverse.count(after)==1;inverse=inverse.replace(after,before)
        check(applied==w2 and inverse==w1,'exact eight worker namespace/failed-storage-only seams')
        a=(HERE/(PREFIX+'controller-v2.py')).read_text();b=(HERE/(PREFIX+'controller-v1.py')).read_text()
        for oldname,newname in [("f'admitted-gpu{card}-v1.json'","f'admitted-gpu{card}-v2.json'"),("f'prepare-gpu{card}-v1.json'","f'prepare-gpu{card}-v2.json'"),("PREFIX+'worker-v1.py'","PREFIX+'worker-v2.py'")]:
            assert a.count(newname)==1;a=a.replace(newname,oldname)
        check(a==b,'exact three controller namespace seams only')
    finally:
        if workspace is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:os.environ['CUBLAS_WORKSPACE_CONFIG']=workspace
    return dict(schema='CUDA_graph_cleanup_successor_targeted_CPU_proof_v2',passed=True,checks=len(checks),passed_checks=checks,
        seconds=time.monotonic()-began,prior_21_cases_replayed=False,reused_21_case_receipt=ref(HERE/(PREFIX+'proof-v1.json')),
        source_pins=[ref(HERE/(PREFIX+n)) for n in ('candidate-v2.py','worker-v2.py','controller-v2.py')],
        framework_imports=0,GPU_calls=0,tensor_or_reference_payload_bytes=0,actual_capture_fit_numerical_held=True)

if __name__=='__main__':
    d=run();(HERE/(PREFIX+'proof-v2.json')).write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(dict(passed=d['passed'],checks=d['checks'],seconds=d['seconds'])))
