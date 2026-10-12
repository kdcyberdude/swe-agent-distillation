"""CPU mask/group-index/stable-partial-merge proof; no Triton/Torch imports."""
import ast, builtins, hashlib, importlib.util, inspect, json, linecache, pathlib, resource, time, types
import numpy as np
H=pathlib.Path(__file__).parent
PATH=H/'baseline32k-D512-GQA-decode-candidate-v1.py'
OUT=H/'baseline32k-D512-GQA-decode-CPUproof-v1.json'

def bf16_represented(x):
    x=np.asarray(x,dtype=np.float32);bits=x.view(np.uint32)
    return ((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)

def stable_partial(scores,values,allowed,splits):
    H,N=scores.shape;D=values.shape[-1];chunk=(N+splits-1)//splits
    maxima=[];denominators=[];outputs=[]
    for part in range(splits):
        m=np.full(H,-np.inf,dtype=np.float32);l=np.zeros(H,np.float32);o=np.zeros((H,D),np.float32)
        for base in range(part*chunk,min((part+1)*chunk,N),16):
            end=min(base+16,(part+1)*chunk,N);mask=allowed[:,base:end]
            s=np.where(mask,scores[:,base:end],-np.inf).astype(np.float32)
            new_m=np.maximum(m,s.max(-1));safe=np.where(np.isneginf(new_m),0,new_m)
            alpha=np.exp(m-safe);p=np.where(mask,np.exp(s-safe[:,None]),0).astype(np.float32)
            l=l*alpha+p.sum(-1);o=o*alpha[:,None]+p@values[base:end].astype(np.float32);m=new_m
        maxima.append(m);denominators.append(l);outputs.append(o)
    maxima=np.stack(maxima,1);denominators=np.stack(denominators,1);outputs=np.stack(outputs,1)
    global_m=maxima.max(1);safe=np.where(np.isneginf(global_m),0,global_m)
    weight=np.where(denominators>0,np.exp(maxima-safe[:,None]),0)
    total=(weight*denominators).sum(1)
    answer=(outputs*weight[:,:,None]).sum(1)/np.maximum(total[:,None],1e-30)
    return answer,{'zero_mass_splits':int((denominators==0).sum()),'nonfinite_output':int((~np.isfinite(answer)).sum())}

def run():
    began=time.monotonic();checks=[]
    spec=importlib.util.spec_from_file_location('private_decode',PATH);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    tree=ast.parse(PATH.read_text());kernel=ast.parse(m.KERNEL_SOURCE)
    assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name.split('.')[0] in ('torch','triton') for a in n.names) for n in tree.body)
    compile(m.KERNEL_SOURCE,'<compile-only kernels>','exec')
    partial=next(n for n in kernel.body if isinstance(n,ast.FunctionDef) and n.name=='_partial')
    dotcalls=[n for n in ast.walk(partial) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='dot']
    assert len(dotcalls)==2 and any(k.arg=='input_precision' and isinstance(k.value,ast.Constant) and k.value.value=='ieee' for k in dotcalls[1].keywords)
    assert 'probabilities.to(' not in m.KERNEL_SOURCE
    checks.append('import_safe_and_probabilityFP32_IEEE_notBF16_or_TF32')
    shim=types.SimpleNamespace(jit=lambda fn:fn,language=types.SimpleNamespace(constexpr=object()))
    def fake_import(name,*args,**kwargs):
        assert name in ('triton','triton.language')
        return shim
    namespace={'__name__':'cpu_kernel_source_facade','__builtins__':dict(vars(builtins),__import__=fake_import)}
    filename=str(PATH.resolve())+'::<grouped_kernel>'
    linecache.cache[filename]=(len(m.KERNEL_SOURCE),None,m.KERNEL_SOURCE.splitlines(True),filename)
    exec(compile(m.KERNEL_SOURCE,filename,'exec'),namespace)
    assert 'def _partial(' in inspect.getsource(namespace['_partial'])
    assert 'def _merge(' in inspect.getsource(namespace['_merge'])
    checks.append('same_owned_kernel_linecache_inspect_source_namespace_without_framework_imports')
    rows=[];rng=np.random.default_rng(20261012)
    for B,H,N,offset,start,end,splits in ((1,8,129,128,0,129,1),(1,32,129,128,0,129,64),
      (2,8,129,127,4,128,64),(2,32,129,127,4,128,64),(1,8,17,10,3,11,64),
      (1,8,257,256,0,257,256)):
        m.validate_geometry((B,H,1,512),(B,H//8,N,512),offset,start,end,False,(False,)*3)
        q=bf16_represented(rng.normal(size=(B,H,512)));k=bf16_represented(rng.normal(size=(B,H//8,N,512)))
        v=bf16_represented(rng.normal(size=k.shape))
        maximum=0.;rel=0.;empty=0
        for b in range(B):
            for group in range(H//8):
                # Exact head→KV mapping head//8; no repeated payload allocation.
                qs=q[b,group*8:(group+1)*8];ks=k[b,group];vs=v[b,group]
                scores=qs@ks.T;key=np.arange(N)
                allowed=np.broadcast_to((key>=start)&(key<end)&(key<=offset),(8,N)).copy()
                assert allowed[0].sum()==min(offset,end-1)-start+1
                if offset>0:assert not np.array_equal(allowed[0],key<=0)
                # Exercise explicit per-head bool masks as well as broadcast masks.
                allowed[1,::5]=False
                answer,meta=stable_partial(scores,vs,allowed,splits)
                high_scores=qs.astype(np.float64)@ks.astype(np.float64).T
                high_scores=np.where(allowed,high_scores,-np.inf)
                p=np.exp(high_scores-high_scores.max(1)[:,None]);p/=p.sum(1)[:,None]
                ref=p@vs.astype(np.float64);delta=answer-ref
                maximum=max(maximum,float(abs(delta).max()));rel=max(rel,float(np.linalg.norm(delta)/np.linalg.norm(ref)))
                empty+=meta['zero_mass_splits'];assert meta['nonfinite_output']==0
                assert rel<=1e-5
        rows.append({'B':B,'Hq':H,'N':N,'splits':splits,'offset':offset,'valid_range':[start,end],
          'FP32_model_relative_L2_vs_FP64':rel,'maximum_absolute_error':maximum,'zero_mass_splits':empty})
    checks.append('represented_BF16_group_mapping_offset_padding_explicit_masks_empty_splits_stable_merge')
    extreme=np.array([[10000.,9999.,-10000.,0.]]*8,np.float32);values=np.arange(4*3,dtype=np.float32).reshape(4,3)
    answer,_=stable_partial(extreme,values,np.ones((8,4),bool),64)
    expected=(values[0]+np.exp(-1.)*values[1])/(1+np.exp(-1.))
    assert np.max(abs(answer-expected))<1e-5 and np.isfinite(answer).all()
    checks.append('large_logit_stable_merge_no_overflow')
    zeros,meta=stable_partial(extreme,values,np.zeros((8,4),bool),64)
    assert np.array_equal(zeros,np.zeros_like(zeros)) and meta['nonfinite_output']==0
    checks.append('all_masked_split_zero_contribution_and_all_masked_row_safe_zero')
    # Runtime protocol excludes an entirely masked row unless caller explicitly qualifies it.
    for shape,kv,offset,start,end,training,grads in (
      ((1,16,1,512),(1,2,129,512),128,0,129,False,(False,)*3),
      ((1,8,2,512),(1,1,129,512),128,0,129,False,(False,)*3),
      ((1,8,1,256),(1,1,129,256),128,0,129,False,(False,)*3),
      ((1,8,1,512),(1,1,129,512),128,0,129,True,(False,)*3),
      ((1,8,1,512),(1,1,129,512),128,0,129,False,(True,False,False)),
      ((1,8,1,512),(1,1,129,512),2,4,129,False,(False,)*3)):
        try:m.validate_geometry(shape,kv,offset,start,end,training,grads)
        except AssertionError:pass
        else:raise AssertionError('negative geometry accepted')
    checks.append('reject_training_autograd_wrong_Q_D_grouping_absolute_ranges')
    return {'status':'PASS_CPU_ONLY','passed':True,'checks':checks,'cases':rows,
      'candidate_sha256':hashlib.sha256(PATH.read_bytes()).hexdigest(),
      'kernel_source_sha256':hashlib.sha256(m.KERNEL_SOURCE.encode()).hexdigest(),
      'wall_s':time.monotonic()-began,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'qualification':{'CPU_mask_index_partial_merge':True,'Triton_compilation':False,'GPU_numerical':False,
        'GPU_repeatability':False,'bandwidth_or_speedup':False,'model_or_GRPO_quality':False},
      'note':'NumPy stable-online split-merge model uses represented BF16 data and FP32 intermediates; actual GPU reduction/compiler routes remain untested.'}

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1500*1024**2,1500*1024**2))
    result=run();OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'passed':result['passed'],'checks':len(result['checks']),'wall_s':result['wall_s']}))
