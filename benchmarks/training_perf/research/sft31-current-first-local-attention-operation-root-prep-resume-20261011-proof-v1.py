"""Focused metadata recovery and exact original operation pre-framework plan proof."""
import ast, copy, hashlib, json, os, resource, sys, time
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-first-local-attention-operation-root-prep-resume-20261011-'
sys.dont_write_bytecode=True

def load(path,name):
    ns={'__name__':name,'__file__':str(path)};exec(compile(path.read_bytes(),str(path),'exec'),ns)
    return SimpleNamespace(**ns)

def rejected(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Corrupt semantic fixture accepted')

def main():
    started=time.monotonic();source_bytes=0
    def audit(event,args):
        nonlocal source_bytes
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(args[0]);mode=args[1]
            if p.suffix in ('.safetensors','.pt','.bin') or 'sources' in p.parts:
                raise AssertionError('Payload/archive open forbidden: '+str(p))
            if isinstance(mode,str) and any(c in mode for c in 'wax+'):
                if p not in (HERE/(PREFIX+'proof-v1.json'),HERE/(PREFIX+'metadata-closure-v1.json')):
                    raise AssertionError('Reserved/external output write forbidden: '+str(p))
            if p.is_file() and p.suffix=='.py':
                source_bytes+=p.stat().st_size;assert source_bytes<=64*2**20
    sys.addaudithook(audit)
    reader=load(HERE/(PREFIX+'metadata-reader-v1.py'),'independent_metadata_recovery')
    helper=load(HERE/(PREFIX+'admission-helper-v1.py'),'held_root_assembly')
    meta=reader.Metadata();prep=meta.read(reader.PREP);actual=reader.close(meta)
    assert actual['parent_C0_exit_code']==1 and not actual['parent_job_success'] and actual['child_exit_code']==0
    assert actual['payload_bytes_read']==0 and actual['metadata_postcheck_recovery']
    assert actual['verified_combined_closure']['counts']==dict(reader.validators(prep)[0].worker.counts(1))
    validators=reader.validators(prep);reader.close.__globals__['validators']=lambda _:validators
    gates=['actual full combined validator recovery','unchanged all-six observer metadata/stat verifier',
           'retained exact missing-key control','all220 names and warm/reset Adam1 rows','all-six native cleanup',
           'only one new predicate source inverse; no raw alias injection']
    changes=(('result.json',lambda v:v['measured_loop'].__setitem__('updates',2)),
        ('raw-resident-route-rank5.json',lambda v:v['stats']['layer_protocol'].__setitem__('private_VJP_calls',1399)),
        ('raw-resident-route-rank5.json',lambda v:v['stats']['layer_protocol']['gate_up_base_cache'].__setitem__('actual_equal_checks',959)),
        ('raw-resident-route-rank5.json',lambda v:v['stats']['two_buffer_prefetch'].__setitem__('slots_released',False)),
        ('rank5.attention.json',lambda v:v.__setitem__('GPU_UUID','foreign')),
        ('rank5.attention.json',lambda v:v.__setitem__('phases',['forward','backward'])),
        ('rank5.attention.json',lambda v:v['original_example'].__setitem__('original_example_index',3)),
        ('rank5.attention.json',lambda v:v['tensors'][0].__setitem__('shape',[1])),
        ('rank5.attention.json',lambda v:v.__setitem__('same_forward_saved_QKV_VJP',False)),
        ('rank5.attention.json',lambda v:v.__setitem__('numerical_qualified',True)))
    for name,change in changes:
        class RAM:
            def __init__(self):self.records=meta.records.copy();self.bytes=meta.bytes
            def read(self,path):
                value=copy.deepcopy(meta.read(path))
                if Path(path)==reader.ACTIVE/name:change(value)
                return value
            def bytes_read(self,path):return meta.bytes_read(path)
        rejected(lambda:reader.close(RAM()))
    capture=meta.read(reader.ACTIVE/'rank5.attention.json')
    review=meta.read(reader.HERE/'sft31-current-first-local-attention-root-review-resume-20261011-review-v1.json')
    reference=lambda name,value:helper.ref(reader.HERE/(PREFIX+name),helper.encode(value))
    records=dict(source_review=review,cost=dict(approved=True,contract=prep['operation_contract']),
        capture_metadata=capture,capture_metadata_closure=actual)
    inputs=dict(schema='sft31_root_first_local_attention_operation_inputs_v1',root_authorized=True,
        preparation=meta.records[str(reader.PREP)],physical_GPU=5,GPU_UUID=capture['GPU_UUID'])
    for key in records:inputs[key]=reference('synthetic-'+key+'.json',records[key])
    worker=dict(path=str(helper.ENTRY),bytes=16407,sha256=helper.WORKER_SHA)
    authority=dict(root_authorized=True,job_label='sft31_current_first_local_attention_same_input_operation_resume_20261011_gpu5_v1',
        worker=worker,cost=inputs['cost'],GPU_physical=5,GPU_UUID=capture['GPU_UUID'],boot_id='fixture-boot',
        excluded_GPU6=True,exclusive_pair_screen=True,current_owner_and_lease_check_passed=True,
        checked_monotonic_ns=100,queue_math_environment={'NUMEXPR_NUM_THREADS':'1'})
    records['current_authority']=authority;inputs['current_authority']=reference('synthetic-authority.json',authority)
    # The capture closure pin names the original actual selected metadata, not a synthetic alias.
    inputs['capture_metadata']=actual['capture_metadata']
    products=helper.construct(inputs,records,prep,worker,101,'fixture-boot')
    plan,job=map(json.loads,(products[1],products[3]))
    assert job['source_sha256']=={**prep['source_sha256'],str(reader.PREP):reader.PREP_SHA,
        str(products[0]):hashlib.sha256(products[1]).hexdigest(),
        **{inputs[k]['path']:inputs[k]['sha256'] for k in ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')}}
    # Actual queue validator, structural-only. Root/current hash/locks remain runtime responsibilities.
    queue_source=(reader.ROOT/'benchmarks/training_perf/gpu_queue.py').read_text()
    node=next(n for n in ast.parse(queue_source).body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    ns=dict(Path=Path,ROOT=reader.ROOT,SCRIPTS=reader.ROOT/'benchmarks/training_perf',math=__import__('math'),sys=sys)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_queue_validate_ast','exec'),ns)
    ns['validate'](job,verify_sources=False)
    gates.append('exact original queue structural validation; no queue invocation')
    # Execute actual frozen operation admission body up to its fresh-source loop; RAM metadata only.
    operation=load(helper.ENTRY,'original_operation_preflight')
    raw=helper.ENTRY.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='admission')
    stop=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='total' for t in n.targets))
    node.body=node.body[:stop]
    memory={str(products[0]):products[1],str(reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']/'job.json'):products[3]}
    class RAMPath:
        def __init__(self,p):self.p=Path(p)
        def __str__(self):return str(self.p)
        def __fspath__(self):return str(self.p)
        def __truediv__(self,p):return RAMPath(self.p/p)
        @property
        def parent(self):return RAMPath(self.p.parent)
        def is_absolute(self):return self.p.is_absolute()
        def resolve(self):return self
        def is_file(self):return str(self) in memory
        def is_symlink(self):return False
        def exists(self):return str(self) in memory
        def stat(self):return SimpleNamespace(st_size=len(memory[str(self)]))
        def read_bytes(self):return memory[str(self)]
        def read_text(self):assert str(self)=='/proc/sys/kernel/random/boot_id';return 'fixture-boot'
        def __eq__(self,other):return str(self)==str(other)
    ns=vars(operation).copy();ns.update(Path=RAMPath,ROOT=RAMPath(reader.ROOT),small=lambda ref: prep if ref==inputs['preparation'] else records[next(k for k in records if inputs[k]==ref)],
        os=SimpleNamespace(environ={**{k:'1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},
            'CUDA_VISIBLE_DEVICES':capture['GPU_UUID'],'CUBLAS_WORKSPACE_CONFIG':':4096:8'}),
        sys=SimpleNamespace(argv=job['command'][1:]))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_operation_admission_before_source_loop','exec'),ns)
    ns['admission'](str(products[0]),hashlib.sha256(products[1]).hexdigest(),job['command'][-1])
    gates.append('real original operation pre-framework admission predicates with serialized RAM job/plan')
    negatives=len(changes)
    for key in list(prep['mandatory_provider_paths']):
        changed=copy.deepcopy(records);changed['source_review']['reviewed_source_sha256'].pop(key)
        rejected(lambda:helper.construct(inputs,changed,prep,worker,101,'fixture-boot'));negatives+=1
    for mutate in (lambda r:r['capture_metadata_closure'].__setitem__('passed',False),
        lambda r:r['capture_metadata_closure'].__setitem__('parent_job_success',True),
        lambda r:r['current_authority'].__setitem__('checked_monotonic_ns',-61*10**9),
        lambda r:r['current_authority']['queue_math_environment'].__setitem__('NUMEXPR_NUM_THREADS','4'),
        lambda r:r['cost'].__setitem__('approved',False)):
        changed=copy.deepcopy(records);mutate(changed)
        rejected(lambda:helper.construct(inputs,changed,prep,worker,101,'fixture-boot'));negatives+=1
    rejected(lambda:helper.construct({**inputs,'physical_GPU':4},records,prep,worker,101,'fixture-boot'));negatives+=1
    gates.append('provider/prerequisite/failed-parent/fresh-authority/GPU4 conditional negatives')
    assert not any(name.split('.')[0] in ('torch','numpy','triton','safetensors') for name in sys.modules)
    result=dict(passed=True,gates=gates,negative_controls=negatives,actual_capture_metadata_recovery_passed=True,
        payload_bytes_read=0,source_bytes=source_bytes,metadata_bytes=meta.bytes,wall_seconds=time.monotonic()-started,
        RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_pins={str(HERE/(PREFIX+n)):hashlib.sha256((HERE/(PREFIX+n)).read_bytes()).hexdigest()
            for n in ('metadata-reader-v1.py','admission-helper-v1.py')},
        root_fresh_source_hash_lease_authority_and_actual_operation_held=True,
        queue_NUMEXPR_1_inheritance_required=True,all_qualification_held=True)
    path=HERE/(PREFIX+'proof-v1.json');data=helper.encode(result)
    with path.open('xb') as handle:handle.write(data)
    print(json.dumps(dict(passed=True,gates=len(gates),negatives=negatives,proof=helper.ref(path,data))))

if __name__=='__main__':main()
