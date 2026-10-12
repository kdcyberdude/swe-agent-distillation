"""CPU source and owned-route lifecycle proof; native constructor remains GPU-qualified separately."""
import ast,contextlib,hashlib,importlib.util,json,pathlib,resource,subprocess,sys,tempfile,time,types
H=pathlib.Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    started=time.monotonic();checks=[]
    candidate=H/'baseline32k-large-D512-prealigned-bias-integration-v1.py';renderer=H/'baseline32k-large-D512-prealigned-bias-integration-renderer-v1.py'
    module=load(candidate,'owned_bias_integration');leaf=load(renderer,'owned_bias_renderer')
    core_path=H/'baseline32k-large-prealigned-bias-router-candidate-v1.py';core=load(core_path,'old_cap_router')
    router_path=H/'rl32k_baseline_audit_20261012/gemma512_attention_router_v2.py';primitive=H/'baseline32k-D512-prealigned-bool-bias-candidate-v1.py'
    source=router_path.read_text();owned=module.owned_router_source(core,source);tree=ast.parse(owned)
    routed=lambda src:next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='routed')
    old_route=routed(source);new_route=routed(owned)
    body=[n for n in new_route.body if not(isinstance(n,ast.If) and '_baseline_convert_bool_mask' in ast.unparse(n))]
    assert ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=old_route.body,type_ignores=[]),include_attributes=False)
    assert len([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_baseline_convert_bool_mask'])==1
    assert 'id(module) in _baseline_owned_module_ids' in owned
    assert core.prepare_primitive(primitive.read_text()).replace("assert count*2<=8*2**30, 'Rootexplicit8GiB integration mask cap'","assert count*2<=1024*2**20, 'Boundedoperation constructor<=1GiB; full31Kmodel integration held'")==primitive.read_text()
    count,size=core.bound_layout((1,1,31629,31629),31632,4*2**30,2*2**30,30*2**30)
    assert count==1000488528 and size==2000977056 and count<core.MAX_INDEX_ELEMENTS
    checks.append('Sole owned bool-mask conversion predicate; all native QKV/repeat8/scale/dropout/causal/backend/restore body unchanged; existing cap-only primitive clone reused')
    rendered_source=H/'rl32k_baseline_audit_20261012/large_group8_v2_rendered.py';original=rendered_source.read_text();derived=leaf.render(original)
    assert derived.replace(leaf.AFTER,leaf.BEFORE,1)==original and original.count(leaf.BEFORE)==1
    assert derived.index('_owned_D512_modules=capture_owned_modules')>derived.index('trainer=scope')
    final_bodies=lambda text:[ast.dump(ast.Module(body=n.finalbody,type_ignores=[]),include_attributes=False)
        for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Try) and n.finalbody]
    assert final_bodies(original)==final_bodies(derived)
    # The renderer inverse includes every old finally statement, optimizer/learner/dataset expression.
    assert 'if restore_attention is not None:restore_attention()' in derived
    checks.append('Whole native leaf exact inverse: one after-PEFT model ownership handoff; original finally restoration and all trainer/math/input expressions retained')
    class Gemma4TextAttention:
        def __init__(self,index):
            self.config=types.SimpleNamespace(hidden_size=5376,intermediate_size=21504,num_hidden_layers=60,num_attention_heads=32,num_global_key_value_heads=4,global_head_dim=512,num_kv_shared_layers=0,attention_k_eq_v=True,attention_dropout=0.)
            self.layer_idx=index;self.layer_type='full_attention';self.is_sliding=False;self.head_dim=512;self.num_key_value_groups=8;self.scaling=1.;self.is_causal=True
    owners=tuple(Gemma4TextAttention(i) for i in module.LAYER_IDS)
    class Lookalike:pass
    look=Lookalike();look.__dict__.update(owners[0].__dict__)
    class Model:
        def named_modules(self):return [('peft.base_model.model.layers.'+str(i),m) for i,m in enumerate(owners)]+[('foreign_lookalike',look)]
    assert module.capture_owned_modules(Model(),Gemma4TextAttention)==owners
    def reject(name,fn):
        try:fn()
        except AssertionError:checks.append(name)
        else:raise AssertionError('Expected rejection: '+name)
    reject('Missing owned pointer rejects',lambda:module.install_gemma512_router(None,{},owned_modules=owners[:-1]))
    reject('Duplicate owned pointer rejects',lambda:module.install_gemma512_router(None,{},owned_modules=owners[:-1]+owners[:1]))
    owners[0].config.hidden_size=1536;reject('Wrong E2B configuration rejects',lambda:module.capture_owned_modules(Model(),Gemma4TextAttention));owners[0].config.hidden_size=5376
    device=types.SimpleNamespace(index=0)
    class Tensor:
        def __init__(self,shape,dtype='BF16',strides=None):
            self.shape=tuple(shape);self.dtype=dtype;self.device=device;self.is_cuda=True;self.requires_grad=False;self.ndim=len(shape);self._stride=strides or (shape[1]*shape[2]*shape[3],shape[2]*shape[3],shape[3],1)
        def dim(self):return self.ndim
        def stride(self,k=None):return self._stride if k is None else self._stride[k]
        def repeat_interleave(self,n,dim):z=list(self.shape);z[dim]*=n;return Tensor(z,self.dtype)
    calls=[];converts=[];contexts=[];registry={'sdpa':lambda *a,**k:('ORIGINAL',None)};original_registry=registry['sdpa'];original_spec=importlib.util.spec_from_file_location
    original_modules={name:sys.modules.get(name) for name in ('torch','torch.nn','torch.nn.attention','transformers','transformers.modeling_utils','triton')}
    torch=types.ModuleType('torch');torch.bool='BOOL';torch.bfloat16='BF16';torch.compiler=types.SimpleNamespace(is_compiling=lambda:False)
    torch.cuda=types.SimpleNamespace(get_device_properties=lambda d:types.SimpleNamespace(major=12,minor=0),mem_get_info=lambda d:(8*2**30,32*2**30),memory_allocated=lambda d:2*2**30)
    class Output:
        def transpose(self,*a):return self
        def contiguous(self):return self
    failure=[False]
    def sdpa(*args,**kwargs):
        calls.append((args,kwargs));assert contexts[-1]=='EFFICIENT'
        if failure[0]:raise RuntimeError('native-FW-error-witness')
        return Output()
    torch.nn=types.ModuleType('torch.nn');torch.nn.functional=types.SimpleNamespace(scaled_dot_product_attention=sdpa)
    attention=types.ModuleType('torch.nn.attention');attention.SDPBackend=types.SimpleNamespace(EFFICIENT_ATTENTION='EFFICIENT')
    @contextlib.contextmanager
    def kernel(backends):
        assert backends==['EFFICIENT'];contexts.append('EFFICIENT')
        try:yield
        finally:contexts.append('EXIT')
    attention.sdpa_kernel=kernel;utils=types.ModuleType('transformers.modeling_utils');utils.ALL_ATTENTION_FUNCTIONS=registry
    for name,value in [('torch',torch),('torch.nn',torch.nn),('torch.nn.attention',attention),('transformers',types.ModuleType('transformers')),('transformers.modeling_utils',utils),('triton',types.ModuleType('triton'))]:sys.modules[name]=value
    # Read actual closed qualification metadata; fake only constructor execution and hardware APIs.
    readout=H/'baseline32k-D512-prealigned-bool-bias-closed-readout-v1.json';qualified=json.loads(readout.read_text());assert qualified['both_operations_qualified']
    references=[]
    for job in qualified['jobs']:
        entry=next(e for e in job['evidence'] if e['path'].endswith('/probe/result.json'));p=pathlib.Path(entry['path']);assert sha(p)==entry['sha256'];references.append({'path':str(p),'sha256':sha(p)})
    admission=json.loads((H/'rl32k_baseline_audit_20261012/large_pilot_admitted_group8_cost_v6.json').read_text())
    virtual={row['container_path']:pathlib.Path(row['host_path']) for row in admission['read_only_model_mounts'] if 'sdpa512-reference' in row['container_path']}
    old_read_bytes=pathlib.Path.read_bytes
    with tempfile.TemporaryDirectory(prefix='owned-bias-proof-') as temp:
        basis=pathlib.Path(temp)/'CPU-basis.json';basis.write_text(json.dumps(dict(schema='baseline32k_prealigned_bias_router_basis_v1',root_authorized_prefill_screen=True,primitive_source_sha256=core.PRIMITIVE_SHA,router_source_sha256=core.ROUTER_SHA,integration_max_bias_bytes=core.MAX_BIAS_BYTES,numerically_qualified_SM=['12.0','8.9'],passed_closed_primitive_operations=True,owned_operation_cleanup_verified=True,primitive_reference_evidence=references,per_device_Torch_allocated_limit_bytes={'0':30*2**30},CPU_FACADE_NOT_AUTHORITY=True)))
        def spec(name,path,*args,**kwargs):
            result=original_spec(name,path,*args,**kwargs)
            if name=='_private_frozen_cap_only_bias_router':
                execute=result.loader.exec_module
                def patched(obj):
                    execute(obj);obj.BASIS=basis;obj.ROUTER=router_path;obj.PRIMITIVE=primitive
                    clone=obj.clone_function
                    def replaced(mod,text,name,extra):
                        if name!='create_bias':return clone(mod,text,name,extra)
                        def maker(t,triton):
                            def convert(mask):
                                physical,padded,_=load(primitive,'layout_only').layout(mask.shape,mask.stride());converts.append(mask)
                                return Tensor(mask.shape,'BF16',(physical[1]*physical[2]*padded,physical[2]*padded,padded,1))
                            return convert
                        return maker
                    obj.clone_function=replaced
                result.loader.exec_module=patched
            return result
        try:
            importlib.util.spec_from_file_location=spec;pathlib.Path.read_bytes=lambda p:old_read_bytes(virtual[str(p)]) if str(p) in virtual else old_read_bytes(p)
            module.CORE=core_path;result={};restore=module.install_gemma512_router(torch,result,owned_modules=owners);route=registry['sdpa']
            q=Tensor((1,32,64,512));kv=Tensor((1,4,97,512));mask=Tensor((1,1,64,97),'BOOL');foreign=Gemma4TextAttention(5)
            route(owners[0],q,kv,kv,mask,scaling=1.);assert len(converts)==1 and calls[-1][1]['attn_mask'] is not mask and calls[-1][1]['attn_mask'].dtype=='BF16'
            route(foreign,q,kv,kv,mask,scaling=1.);assert len(converts)==1 and calls[-1][1]['attn_mask'] is mask
            for unchanged in (None,Tensor((1,1,64,97),'BF16')):
                route(owners[0],q,kv,kv,unchanged,scaling=1.);assert len(converts)==1 and calls[-1][1]['attn_mask'] is unchanged
            route(owners[0],Tensor((1,8,64,512)),Tensor((1,1,97,512)),Tensor((1,1,97,512)),mask,scaling=1.);assert len(converts)==1 and calls[-1][1]['attn_mask'] is mask
            assert calls[0][0][0] is q and calls[0][0][1].shape[1]==calls[0][0][2].shape[1]==32 and calls[0][1]['scale']==1. and calls[0][1]['dropout_p']==0. and calls[0][1]['is_causal'] is False
            failure[0]=True
            try:route(owners[0],q,kv,kv,mask,scaling=1.)
            except RuntimeError as error:assert str(error)=='native-FW-error-witness'
            else:raise AssertionError('Native error hidden')
            finally:restore()
            assert registry['sdpa'] is original_registry and result['owned_D512_prealigned_bias_binding']['restored'] and torch.nn.functional.scaled_dot_product_attention is sdpa
            checks.append('Actual composed installer/owned router CPU facades: owned-only conversion, foreign/small/None/additive unchanged, exact Q/repeatKV8/scale/dropout/causal/backend and native-error finally restoration')
        finally:
            importlib.util.spec_from_file_location=original_spec;pathlib.Path.read_bytes=old_read_bytes
            for name,value in original_modules.items():
                if value is None:sys.modules.pop(name,None)
                else:sys.modules[name]=value
    for p in (candidate,renderer):
        plain=subprocess.run([sys.executable,'-B',str(p)],capture_output=True,text=True,check=True);assert json.loads(plain.stdout)['default_off']
    return dict(schema=1,passed=True,checks=checks,source_sha256={str(p):sha(p) for p in (candidate,renderer,core_path,router_path,primitive,rendered_source,readout,pathlib.Path(__file__))},required_fullB1_backing_bytes=size,constructor_kernel_arithmetic_unchanged=True,existing_private_cap_only_path_reused=True,closed_primitive_numerical_basis_earned=True,framework_GPU_Docker_queue_calls=0,seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,qualification='Source/CPU pointer-routing and finally lifecycle proof plus retained primitive GPU receipts. No actual full-size allocation, live model binding, learner, quality or speed promotion.')
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));report=run();p=H/'baseline32k-large-D512-prealigned-bias-integration-CPUproof-v1.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':True,'seconds':report['seconds'],'checks':len(report['checks'])}))
