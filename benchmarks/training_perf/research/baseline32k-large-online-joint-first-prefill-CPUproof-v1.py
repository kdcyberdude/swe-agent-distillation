"""CPU-only actual source inverses, prefill delegation, and seven-FD ingress."""
import argparse
import ast
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace, FunctionType, CodeType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-online-joint-first-prefill-'


def load(name):
    path = HERE/(PREFIX+name+'-v1.py')
    spec = importlib.util.spec_from_file_location('_CPU_'+name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def proof():
    began = time.monotonic(); checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def rejects(name, action):
        try: action()
        except (AssertionError, ValueError, BlockingIOError): checks.append(name)
        else: raise AssertionError('Required reject: '+name)
    binding, worker, parent = (load(name) for name in ('binding','worker','controller'))
    native, _, _ = worker.original().render_worker()
    changed, changes = worker.transform(native)
    inverse = changed
    for item in reversed(changes): inverse = inverse.replace(item['after'], item['before'], 1)
    check('Exact whole-worker inverse to original native/witness control', inverse == native)
    rejects('Wrong native worker source rejects', lambda: worker.transform(native+'\n'))
    ns = parent.namespace(); source, delta = parent.transform(parent.ORIGINAL.read_text())
    inverse = source
    for item in reversed(delta): inverse = inverse.replace(item['after'], item['before'])
    check('Exact whole-parent inverse to copied-runtime14', inverse == parent.ORIGINAL.read_text())
    check('Private actual AP/owner route', ns['AP'].name == parent.AP_NAME and ns['OWNER'] == parent.LABEL)
    check('Actual copy-only runtime and no keeper consumer dependency', 'verify_copy_runtime' in ns and 'keeper' not in ns['consumer_command'].__code__.co_names)
    plan = dict(GPU_UUIDs=['GPU-'+str(i) for i in range(6)], allowed_CPU_ids=list(range(26)),
                private_cache_path=str(ns['DURABLE_BASE']/(parent.LABEL+'-cache')),
                worker=dict(path=str(HERE/(PREFIX+'worker-v1.py'))),read_only_model_mounts=[],
                environment=ns['PRIVATE_CACHE_ENV'])
    command = ns['consumer_command'](plan, ns['DURABLE_BASE']/parent.LABEL, [0,1,2,3])
    check('Actual command preserves48GiB/4CPU/180s/kill5/DAC scope', command[command.index('--memory')+1]=='48g'
          and command[command.index('--cpus')+1]=='4' and '180s' in command and '--kill-after=5s' in command
          and command[command.index('--cap-add')+1]=='DAC_READ_SEARCH')
    check('Actual original V9 worker root flag', 'BASELINE32K_UNSLOTH_LARGE_SHARDED_V9_ROOT_ALLOWED=1' in command)
    check('No old V11 root flag', not any('SHARDED_V11_ROOT_ALLOWED' in x for x in command))
    rejects('Wrong CPU count', lambda: ns['consumer_command'](plan, ns['DURABLE_BASE']/parent.LABEL,[0,1,2]))
    bad = copy.deepcopy(plan); bad['environment']['TMPDIR']='/env/tmp'
    rejects('Shared cache environment rejected', lambda: ns['consumer_command'](bad, ns['DURABLE_BASE']/parent.LABEL,[0,1,2,3]))

    class Tensor:
        shape=(2,31488);dtype='BF16';device='cuda:0'
        def stride(self): return (31488,1)
    torch = SimpleNamespace(Tensor=Tensor,is_grad_enabled=lambda:False)
    calls=[]; output=SimpleNamespace(logits=Tensor())
    class Owner:
        def _prefill(self, ids, config, kwargs, *args, **kw):
            calls.append((self,ids,config,kwargs,args,kw))
            if kwargs.get('raise_native'): raise RuntimeError('native failure')
            return output
    def state():
        return dict(entered_calls=0,local_returned_calls=50,global_returned_calls=10,
                    local_errors=0,global_errors=0,native_entire_model_prefill_returned=False)
    ids=Tensor();config=SimpleNamespace(prefill_chunk_size=None,max_new_tokens=1024)
    kwargs=dict(use_cache=True,past_key_values=object()); extra=object(); owner=Owner(); result={'joint_first_prefill':state()}
    restore=binding.bind_prefill(owner,Owner._prefill,torch,result)
    try: owner._prefill(ids,config,kwargs,extra,declared_object=extra)
    except binding.PrefillComplete: pass
    else: raise AssertionError('No private stop')
    check('Stop AFTER original whole-prefill return and same argument objects', len(calls)==1 and calls[0][0] is owner
          and calls[0][1] is ids and calls[0][2] is config and calls[0][3] is kwargs
          and calls[0][4][0] is extra and calls[0][5]['declared_object'] is extra
          and result['joint_first_prefill']['native_entire_model_prefill_returned'] is True)
    check('Private stop distinct from ordinary exception/fallback', not issubclass(binding.PrefillComplete,Exception))
    restore();check('Inherited method identity restored', '_prefill' not in vars(owner) and owner._prefill.__func__ is Owner._prefill)
    for name,change in [('incomplete_layers',lambda r:r['joint_first_prefill'].update(local_returned_calls=49)),
                        ('prior_archive_error',lambda r:r['joint_first_prefill'].update(global_errors=1))]:
        owner=Owner();result={'joint_first_prefill':state()};change(result)
        restore=binding.bind_prefill(owner,Owner._prefill,torch,result)
        rejects(name,lambda:owner._prefill(ids,config,kwargs));restore()
    owner=Owner();result={'joint_first_prefill':state()};restore=binding.bind_prefill(owner,Owner._prefill,torch,result)
    try:owner._prefill(ids,config,dict(use_cache=True,raise_native=True))
    except RuntimeError:check('Original native failure propagates without completion',not result['joint_first_prefill']['native_entire_model_prefill_returned'])
    else:raise AssertionError('Native error swallowed')
    restore()
    for name,attr,value in [('chunked_prefill','prefill_chunk_size',512),('changed_cache_budget','max_new_tokens',1)]:
        owner=Owner();result={'joint_first_prefill':state()};restore=binding.bind_prefill(owner,Owner._prefill,torch,result)
        config_bad=copy.copy(config);setattr(config_bad,attr,value)
        rejects(name,lambda:owner._prefill(ids,config_bad,kwargs));restore()
    owner=Owner();owner._prefill=lambda:None
    rejects('Unknown prior prefill override rejects',lambda:binding.bind_prefill(owner,Owner._prefill,torch,{'joint_first_prefill':state()}))
    SITE=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages')
    for relative,digest in binding.SOURCE_SHA.items():
        check('Pinned native source '+relative,hashlib.sha256((SITE/relative).read_bytes()).hexdigest()==digest)
    gen=ast.parse((SITE/'transformers/generation/utils.py').read_text())
    prefill=next(n for n in ast.walk(gen) if isinstance(n,ast.FunctionDef) and n.name=='_prefill')
    check('Exact native unchunked prefill returns whole self model call',any(isinstance(n,ast.Return) and isinstance(n.value,ast.Call)
          and isinstance(n.value.func,ast.Name) and n.value.func.id=='self' for n in ast.walk(prefill)))
    compiled=compile((SITE/'transformers/generation/utils.py').read_bytes(),str(SITE/'transformers/generation/utils.py'),'exec',dont_inherit=True)
    def codes(code):
        for child in code.co_consts:
            if isinstance(child,CodeType):yield child;yield from codes(child)
    original_code=next(c for c in codes(compiled) if c.co_name=='_prefill')
    old_site=binding.SITE;binding.SITE=SITE
    try:
        binding.native_code_gate(FunctionType(original_code,{}),'transformers/generation/utils.py','_prefill')
        check('Actual full-source-context function gate accepts original code without executing framework',True)
        rejects('Actual function gate rejects dynamically modified native code',lambda:binding.native_code_gate(lambda:None,'transformers/generation/utils.py','_prefill'))
    finally:binding.SITE=old_site
    caller=(SITE/'unsloth_zoo/temporary_patches/gemma4_flash_sliding.py').read_text()
    check('Unmodified native full-mask predicate precedes sole core call',caller.count('out = _banded_sdpa_core(')==1
          and caller.index('_mask_is_plain_band(attention_mask, Sq, w)')<caller.index('out = _banded_sdpa_core('))

    # Execute the actual new parent's queue_ingress with seven REAL temporary
    # open-file-description flocks. Never open the real workstation lab locks.
    with tempfile.TemporaryDirectory(prefix='joint-prefill-ingress-') as directory:
        root=Path(directory);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
        uuids=plan['GPU_UUIDs'];paths=[lab/'lease.lock',*[lab/'gpu-leases'/(u+'.lock') for u in sorted(uuids)]]
        handles=[]
        try:
            for i,path in enumerate(paths):
                handle=path.open('w+');fcntl.flock(handle,fcntl.LOCK_SH if i==0 else fcntl.LOCK_EX);handles.append(handle)
            job=root/parent.LABEL;output_path=job/'worker';output_path.mkdir(parents=True)
            ap=root/'AP.json';ap.write_text('{}\n');ns['ROOT']=root;ns['AP']=ap
            queued=dict(gpus=list(range(6)),timeout_seconds=220,kind='diagnostic',cpu_threads=4,max_ram_gib=64,
                        max_gpu_memory_mib=parent.CAPS,source_sha256={str(ap):hashlib.sha256(ap.read_bytes()).hexdigest()})
            launch=dict(pid=os.getpid(),uuids=uuids,source_sha256=queued['source_sha256'])
            def write(q=queued,l=launch):
                raw=(json.dumps(q)+'\n').encode();(job/'job.json').write_bytes(raw)
                (job/'launch.json').write_text(json.dumps({**l,'job_sha256':hashlib.sha256(raw).hexdigest()}))
            joined=dict(queue_label=parent.LABEL,GPU_UUIDs=uuids,first_prefill_caps_mib=parent.CAPS)
            write();got=ns['queue_ingress'](output_path,joined)
            check('Actual7ownFDs accepted',got['requested_lock_count']==7 and got['all_requested_locks_held'])
            for name,key,value in [('wrong_kind','kind','performance'),('wrong_timeout','timeout_seconds',221),
                                   ('wrong_RAM','max_ram_gib',48),('missing_card','gpus',[0,1,2,3,4])]:
                bad=dict(queued);bad[key]=value;write(bad)
                rejects(name,lambda:ns['queue_ingress'](output_path,joined))
            for name,key,value in [('wrong_PID','pid',os.getpid()+1),('wrong_UUID','uuids',list(reversed(uuids)))]:
                bad=dict(launch);bad[key]=value;write(queued,bad)
                rejects(name,lambda:ns['queue_ingress'](output_path,joined))
            write();fcntl.flock(handles[-1],fcntl.LOCK_UN)
            rejects('Unheld inherited noncompute reservation rejects',lambda:ns['queue_ingress'](output_path,joined))
            fcntl.flock(handles[-1],fcntl.LOCK_EX)
        finally:
            for handle in handles:handle.close()
    # Exercise the actual new evidence gate with bounded CPU metadata fixtures.
    with tempfile.TemporaryDirectory(prefix='online-joint-basis-') as directory:
        folder=Path(directory);refs=[]
        for index,sm in enumerate(([12,0],[8,9])):
            item=dict(closed=True,passed=True,source_sha256='worker'+str(index),candidate_source_sha256=binding.ONLINE_SHA,
                SM=sm,shape=[2,32,31488,512],oracle_sanity=dict(passed=True),full_output_finite=True,full_LSE_finite=True,
                selected_errors=dict(finite=True,relative_L2=.001,normalized_quantiles=[.001]*5),
                selected_LSE_maximum_error=.0001,maximum_Torch_allocated_bytes=7*2**30)
            path=folder/('SM'+str(index)+'.json');path.write_text(json.dumps(item))
            refs.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),worker_sha256=item['source_sha256'],SM=sm))
        basis=dict(schema='baseline32k_online_joint_first_prefill_basis_v1',root_authorized_prefill_screen=True,
            owned_operation_cleanup_verified=True,primitive_source_sha256=binding.ONLINE_SHA,reference_source_sha256=binding.REFERENCE_SHA,
            binding_source_sha256=hashlib.sha256(Path(binding.__file__).read_bytes()).hexdigest(),closed_long_operations=refs)
        path=folder/'basis.json';path.write_text(json.dumps(basis))
        check('Actual evidence gate accepts joined synthetic closed two-architecture fixture',binding.operation_basis_gate(path)['qualified_SM']==[[12,0],[8,9]])
        for name,key,bad in [('missing_authority','root_authorized_prefill_screen',False),('missing_cleanup','owned_operation_cleanup_verified',False),('wrong_binding','binding_source_sha256','bad'),('wrong_primitive','primitive_source_sha256','bad')]:
            value=copy.deepcopy(basis);value[key]=bad;path.write_text(json.dumps(value))
            rejects(name,lambda:binding.operation_basis_gate(path))
        value=copy.deepcopy(basis);value['closed_long_operations'][1]['SM']=[12,0];path.write_text(json.dumps(value))
        rejects('Cannot use SM120 evidence for SM89',lambda:binding.operation_basis_gate(path))
        value=copy.deepcopy(basis);value['closed_long_operations'][0]['sha256']='bad';path.write_text(json.dumps(value))
        rejects('Changed closed operation bytes reject',lambda:binding.operation_basis_gate(path))

    # Bind source changes explicitly; all unaffected native/root guards are exact.
    old_binding=(HERE/'baseline32k-large-joint-first-prefill-binding-v1.py').read_text()
    new_binding=(HERE/(PREFIX+'binding-v1.py')).read_text()
    pairs=[]
    before=old_binding.splitlines(True);after=new_binding.splitlines(True)
    import difflib
    for tag,a,b,c,d in difflib.SequenceMatcher(a=before,b=after,autojunk=False).get_opcodes():
        if tag!='equal':pairs.append(dict(before=''.join(before[a:b]),after=''.join(after[c:d]),old_line=a,new_line=c))
    inverse=new_binding
    for item in reversed(pairs):
        # Offset application avoids ambiguity from identical removal-only lines.
        rows=inverse.splitlines(True);c=item['new_line'];n=len(item['after'].splitlines(True))
        assert ''.join(rows[c:c+n])==item['after'];rows[c:c+n]=item['before'].splitlines(True);inverse=''.join(rows)
    check('Whole binding inverse to retained original joint1',inverse==old_binding)
    old_tree=ast.parse(old_binding);new_tree=ast.parse(new_binding)
    for name in ('bind_prefill','local_core','native_code_gate','code_signature'):
        left=next(n for n in ast.walk(old_tree) if isinstance(n,ast.FunctionDef) and n.name==name)
        right=next(n for n in ast.walk(new_tree) if isinstance(n,ast.FunctionDef) and n.name==name)
        check('Native frontier/local/source contract exact '+name,ast.dump(left,include_attributes=False)==ast.dump(right,include_attributes=False))
    # Execute the EXACT integration route with tensor metadata facades. This is
    # routing/restoration proof, not a CUDA/JIT/model numerical qualification.
    route=next(n for n in ast.walk(new_tree) if isinstance(n,ast.FunctionDef) and n.name=='counted')
    calls=[];cuda_state={'current':9};grad={'enabled':False};verdict={'passed':True}
    class CudaContext:
        def __init__(self,device):self.device=device
        def __enter__(self):self.prior=cuda_state['current'];cuda_state['current']=self.device.index
        def __exit__(self,*args):cuda_state['current']=self.prior
    class View(Tensor):
        device=SimpleNamespace(index=3)
        dtype='bool'
        def transpose(self,*args):calls.append(('transpose',args));return self
        def contiguous(self):calls.append(('contiguous',));return self
    query=View();key=View();value=View();mask=View();module=SimpleNamespace(layer_idx=5)
    def online(q,k,v,m,*,scale):
        assert (q,k,v,m)==(query,key,value,mask) and scale==1 and cuda_state['current']==3
        calls.append(('candidate',));return query,View()
    online.last_resources={'mock':True}
    def verify(t,q,k,v,m,y,L):
        assert q is query and k is key and v is value and m is mask and y is query and cuda_state['current']==3
        calls.append(('reference',));return dict(verdict)
    def prior(*args,**kwargs):calls.append(('native',args,kwargs));return 'original_result'
    route_state=dict(entered_calls=1,global_entered_calls=0,global_returned_calls=0,global_errors=0,global_rows=[])
    scope=dict(state=route_state,global_ids=frozenset([id(module)]),geometry=binding.geometry,
        torch=SimpleNamespace(Tensor=Tensor,bool='bool',is_grad_enabled=lambda:grad['enabled'],cuda=SimpleNamespace(device=CudaContext)),
        online=online,verified_devices=set(),verify_selected=verify,prior_router=prior)
    exec(compile(ast.Module(body=[route],type_ignores=[]),'<actual owned global route>','exec'),scope)
    got=scope['counted'](module,query,key,value,mask,scaling=1.0,dropout=0.0)
    check('Same actual QKV/mask pointers and shard CUDA guard restored',got==(query,None) and cuda_state['current']==9)
    scope['counted'](module,query,key,value,mask,scaling=1.0,dropout=0.0)
    check('Reference once per actual device; candidate every owned global call',sum(x[0]=='reference' for x in calls)==1 and sum(x[0]=='candidate' for x in calls)==2)
    other=SimpleNamespace(layer_idx=1);extra=object();got=scope['counted'](other,query,key,value,mask,extra,scaling=2.0)
    check('Unowned registry delegates identical objects without added candidate/reference',got=='original_result' and calls[-1][1]==(other,query,key,value,mask,extra) and calls[-1][2]==dict(scaling=2.0))
    grad['enabled']=True;rejects('No backward/grad integration',lambda:scope['counted'](module,query,key,value,mask,scaling=1.0));grad['enabled']=False
    scope['verified_devices'].clear();verdict['passed']=False
    rejects('Actual selected-reference failure retains row and propagates',lambda:scope['counted'](module,query,key,value,mask,scaling=1.0))
    check('CUDA guard restored on actual-reference failure',cuda_state['current']==9 and route_state['global_errors']==2 and not scope['verified_devices'])
    ref_path=HERE/(PREFIX+'selected-reference-v1.py');reftext=ref_path.read_text()
    paid=HERE/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py'
    native_reference=ast.get_source_segment(paid.read_text(),next(n for n in ast.parse(paid.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='reference_selected'))
    extended=ast.get_source_segment(reftext,next(n for n in ast.parse(reftext).body if isinstance(n,ast.FunctionDef) and n.name=='reference_selected'))
    after="            valid=allowed.any(-1)\n            safe=torch.where(valid[None,:,None],scores,torch.zeros_like(scores))\n            probabilities=torch.where(valid[None,:,None],safe.softmax(-1),torch.zeros_like(scores))"
    check('Paid selected-row oracle unchanged except empty-row safety',extended.replace(after,'            probabilities=scores.softmax(-1)')==native_reference)
    # Test ONLY the newly supported empty-row extension on represented BF16 CPU
    # tensors. No CUDA import/allocation, no repetition of paid GPU controls.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch as cpu_torch
    cpu_torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('actual_mask_selected_reference',ref_path)
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    with cpu_torch.no_grad():
        generator=cpu_torch.Generator(device='cpu').manual_seed(20261013)
        q=cpu_torch.randn((2,32,3,512),generator=generator).to(cpu_torch.bfloat16)
        k=cpu_torch.randn((2,4,7,512),generator=generator).to(cpu_torch.bfloat16)
        v=cpu_torch.randn((2,4,7,512),generator=generator).to(cpu_torch.bfloat16)
        masks=cpu_torch.ones((2,1,3,7),dtype=cpu_torch.bool);masks[0,0,0]=False;masks[1,0,2]=False
        y,L=reference.reference_selected(cpu_torch,q,k,v,masks,[0,1,2])
        check('All-masked oracle output exactly zero/LSE negative infinity',bool((y[0,:,0]==0).all() and (y[1,:,2]==0).all() and cpu_torch.isneginf(L[0,:,0]).all() and cpu_torch.isneginf(L[1,:,2]).all()))
        expected=reference.verify_selected(cpu_torch,q,k,v,masks,y.to(cpu_torch.bfloat16),L)
        check('Actual selected verifier accepts empty rows and ordinary valid rows',expected['passed'] and expected['empty_head_rows']==64)
        bad=y.to(cpu_torch.bfloat16);bad[0,0,0,0]=1
        check('Nonzero empty-row candidate fails',not reference.verify_selected(cpu_torch,q,k,v,masks,bad,L)['passed'])
        badL=L.clone();badL[0,0,0]=0
        check('Finite empty-row LSE candidate fails',not reference.verify_selected(cpu_torch,q,k,v,masks,y,badL)['passed'])
    check('CPU tensor extension test never initializes CUDA',not cpu_torch.cuda.is_initialized())

    pins={str(HERE/(PREFIX+name+'-v1.py')):hashlib.sha256((HERE/(PREFIX+name+'-v1.py')).read_bytes()).hexdigest()
          for name in ('binding','worker','controller','CPUproof','selected-reference')}
    return dict(schema='baseline32k_large_online_joint_first_prefill_CPUproof_v1',passed=True,CPU_only=True,
                checks=checks,check_count=len(checks),seconds=time.monotonic()-began,source_sha256=pins,
                rendered_worker_sha256=hashlib.sha256(changed.encode()).hexdigest(),
                worker_inverse=changes,parent_inverse=delta,
                GPU_Docker_queue_model_payload_calls=0,CPU_tensor_reference_extension_only=True,
                CPU_Torch_version=str(cpu_torch.__version__),CUDA_initialized=cpu_torch.cuda.is_initialized(),binding_inverse=pairs,
                held=['actual loaded native binding','B2 first-prefill capacity','numerical/training quality','speed/MFU/bandwidth'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prove',action='store_true')
    args=parser.parse_args()
    if args.prove:
        value=proof();output=HERE/(PREFIX+'CPUproof-v1.json')
        assert not output.exists();output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:value[k] for k in ('passed','check_count','seconds')}))
    else: print('{"default_off":true,"framework_GPU_Docker_calls":0}')
