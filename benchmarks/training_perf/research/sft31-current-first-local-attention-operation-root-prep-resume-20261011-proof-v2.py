"""Focused queue entry repair; unchanged recovery predicates reuse proof V1."""
import ast, copy, hashlib, json, os, resource, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace, FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-first-local-attention-operation-root-prep-resume-20261011-'
sys.dont_write_bytecode=True

def load(path,name):
    ns={'__name__':name,'__file__':str(path)};exec(compile(path.read_bytes(),str(path),'exec'),ns)
    return SimpleNamespace(**ns)

def rejected(call):
    try:call()
    except (ValueError,KeyError,AssertionError,FileExistsError):return
    raise AssertionError('Negative accepted')

def main():
    started=time.monotonic()
    helper=load(HERE/(PREFIX+'admission-helper-v2.py'),'root_helper_successor')
    reader=load(HERE/(PREFIX+'metadata-reader-v1.py'),'passed_metadata_interface')
    meta=reader.Metadata();prep=meta.read(helper.PREP)
    actual=meta.read(HERE/(PREFIX+'metadata-closure-v1.json'))
    # Reuse only the already-passed serialized construction fixture, never author output/main.
    raw=(HERE/(PREFIX+'proof-v1.py')).read_text()
    main_node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    start=next(i for i,n in enumerate(main_node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='capture' for t in n.targets))
    end=next(i for i,n in enumerate(main_node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='products' for t in n.targets))
    body=ast.unparse(ast.Module(body=main_node.body[start:end+1],type_ignores=[]))
    body=body.replace('bytes=16407',"bytes=prep['operation_worker']['bytes']").replace('gpu5_v1','gpu5_v2')
    # Actual predecessor map plus the one freshly hashed new source, matching published new PREP.
    body=body.replace("records = dict(source_review=review,", "review['reviewed_source_sha256'] = dict(prep['source_sha256'])\nrecords = dict(source_review=review,")
    body=body.replace('meta.records[str(reader.PREP)]', 'meta.records[str(helper.PREP)]')
    scope=dict(helper=helper,reader=reader,meta=meta,prep=prep,actual=actual,copy=copy,HERE=HERE,PREFIX=PREFIX)
    exec(compile(body,__file__+':reused_serialized_fixture_only','exec'),scope)
    inputs,records,worker,products=(scope[k] for k in ('inputs','records','worker','products'))
    plan,job=map(json.loads,(products[1],products[3]))
    assert len(prep['source_sha256'])==724 and prep['source_sha256'][str(helper.ENTRY)]==helper.WORKER_SHA
    assert products[0].name.endswith('gpu5-v2.json') and job['label'].endswith('gpu5_v2')
    assert set(prep['source_sha256'])-set(json.loads(reader.PREP.read_bytes())['source_sha256'])=={str(helper.ENTRY)}
    # Execute exact original worker pre-source admission predicates with the same serialized map.
    pstart=next(i for i,n in enumerate(main_node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='operation' for t in n.targets))
    pend=next(i for i,n in enumerate(main_node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Subscript) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='ns'
        and isinstance(n.value.func.slice,ast.Constant) and n.value.func.slice.value=='admission')
    scope.update(load=load,ast=ast,json=json,hashlib=hashlib,Path=Path,SimpleNamespace=SimpleNamespace,job=job,plan=plan)
    preflight=ast.unparse(ast.Module(body=main_node.body[pstart:pend+1],type_ignores=[]))
    preflight=preflight.replace('raw = helper.ENTRY.read_text()', 'raw = operation._compiled')
    exec(compile(preflight,__file__+':real_worker_pre_source_admission','exec'),scope)
    operation=scope['operation'];assert operation._inverse==operation._original
    assert operation.ENTRY==helper.ENTRY and operation.PREP==helper.PREP
    original=load(operation._provider,'preserved_operation_v1')
    for name in ('run_operation','native_result'):
        assert ast.dump(ast.parse(reader.definition(operation._compiled,name)),include_attributes=False)==ast.dump(ast.parse(reader.definition(operation._original,name)),include_attributes=False)
    old_env=os.environ.copy();env={k:v for k,v in old_env.items() if k!='NUMEXPR_NUM_THREADS'}
    completed=subprocess.run([sys.executable,'-B',str(helper.ENTRY)],env=env,capture_output=True,text=True,check=True)
    assert json.loads(completed.stdout)['default_off'] is True
    class BeforePayload(Exception):pass
    events=[]
    with tempfile.TemporaryDirectory(prefix='attention-operation-entry-proof-') as directory:
        target=Path(directory)/'worker'
        class Output:
            def mkdir(self,**kwargs):
                assert kwargs==dict(mode=0o700,exist_ok=False)
                target.mkdir(**kwargs);events.append('mkdir');raise BeforePayload()
        fake_env={}
        def admit(*args):
            assert fake_env['NUMEXPR_NUM_THREADS']=='1';events.append('unchanged_admission_returned');return plan,records['capture_metadata']
        ns=vars(operation).copy();ns.update(admission=admit,Path=lambda _:Output(),os=SimpleNamespace(environ=fake_env))
        run=FunctionType(operation.run.__code__,ns)
        try:run(products[0],hashlib.sha256(products[1]).hexdigest(),job['command'][-1])
        except BeforePayload:pass
        else:raise AssertionError('Did not stop before payload')
        assert events==['unchanged_admission_returned','mkdir'] and target.is_dir()
        rejected(lambda:run(products[0],'fixture',job['command'][-1]))
    # Real original queue output contract: enqueue creates job + sources, not worker.
    qsource=(reader.ROOT/'benchmarks/training_perf/gpu_queue.py').read_text();tree=ast.parse(qsource)
    enqueue=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='enqueue')
    assert '"worker"' not in ast.unparse(enqueue) and "'worker'" not in ast.unparse(enqueue)
    validate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    ns=dict(Path=Path,ROOT=reader.ROOT,SCRIPTS=reader.ROOT/'benchmarks/training_perf',math=__import__('math'),sys=sys)
    exec(compile(ast.Module(body=[validate],type_ignores=[]),'actual_queue_validate','exec'),ns)
    ns['validate'](job,verify_sources=False)
    wrong=copy.deepcopy(job);wrong['environment']['NUMEXPR_NUM_THREADS']='1';rejected(lambda:ns['validate'](wrong,verify_sources=False))
    wrong=copy.deepcopy(records);wrong['source_review']['reviewed_source_sha256'].pop(str(helper.ENTRY))
    rejected(lambda:helper.construct(inputs,wrong,prep,worker,101,'fixture-boot'))
    rejected(lambda:helper.construct({**inputs,'physical_GPU':4},records,prep,worker,101,'fixture-boot'))
    assert not any(n.split('.')[0] in ('torch','numpy','triton','safetensors') for n in sys.modules)
    value=dict(passed=True,gates=['whole original operation inverse: PREP/thread/output seams only',
        'native arithmetic/reference functions identical AST','physical wrapper default-off with NUMEXPR absent',
        'private NUMEXPR1 then unchanged admission then real create-only directory before payload',
        'existing-directory negative before payload','actual queue output/allowed-environment contract',
        'exact original worker pre-source admission with serialized V2 plan/job/map','only one724th source and fresh V2 products',
        'missing new entry and premature GPU4 rejects'],negative_controls=4,
        reused_recovery_proof=helper.ref(HERE/(PREFIX+'proof-v1.json'),(HERE/(PREFIX+'proof-v1.json')).read_bytes()),
        metadata_bytes=meta.bytes,wall_seconds=time.monotonic()-started,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        payload_bytes_read=0,framework_GPU_service_queue_calls=0,all_qualification_held=True,
        source_refs={name:helper.ref(HERE/(PREFIX+name),(HERE/(PREFIX+name)).read_bytes()) for name in
            ('operation-v2.py','operation-preparation-v2.json','admission-helper-v2.py')})
    path=HERE/(PREFIX+'proof-v2.json');data=helper.encode(value)
    with path.open('xb') as handle:handle.write(data)
    print(json.dumps(dict(passed=True,gates=len(value['gates']),proof=helper.ref(path,data))))

if __name__=='__main__':main()
