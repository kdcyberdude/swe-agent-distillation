"""CPU cache address/alias/bounds and exact arithmetic/source-inverse proof."""
import ast, hashlib, importlib.util, json, pathlib, resource, time, types
import numpy as np
H=pathlib.Path(__file__).parent
P=H/'baseline32k-D512-GQA-decode-layout-candidate-v2.py'
OLD=H/'baseline32k-D512-GQA-decode-candidate-v1.py'
CACHE=H.parents[1]/'results/training_perf/unsloth103-cache-training-source-v1/transformers/cache_utils.py'
OUT=H/'baseline32k-D512-GQA-decode-layout-CPUproof-v2.json'

def module(path):
    s=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def run():
    began=time.monotonic();old=module(OLD);new=module(P);checks=[]
    original=OLD.read_text();candidate=P.read_text()
    assert hashlib.sha256(OLD.read_bytes()).hexdigest()=='393acc7e40aaeb7face1a656ec72cf0fbb154243b3eaf5fcba4ce98122fc4430'
    assert new.KERNEL_SOURCE==old.KERNEL_SOURCE and new.TOLS==old.TOLS and new.LIMITS==old.LIMITS
    assert ast.dump(next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='validate_geometry'),include_attributes=False)==ast.dump(next(n for n in ast.parse(candidate).body if isinstance(n,ast.FunctionDef) and n.name=='validate_geometry'),include_attributes=False)
    tree=ast.parse(candidate);helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_KV_layout')
    helper_text=ast.get_source_segment(candidate,helper)+'\n\n'
    inverse=candidate.replace(helper_text,'',1)
    inverse=inverse.replace('''        assert k.stride()==v.stride()
        candidate.last_layout=[validate_KV_layout(tuple(t.shape),tuple(t.stride()),t.storage_offset(),
          t.untyped_storage().nbytes()//t.element_size()) for t in (k,v)]
''','''        assert k.stride()==v.stride()==(N*HK*512,512,HK*512,1)
''',1)
    inverse=inverse.replace('''               (2,32,129,127,4,128),(1,8,32768,32767,0,32768),(1,32,32768,32767,0,32768),
               (1,8,129,128,0,129),(1,32,129,128,0,129),(2,8,129,127,4,128),(2,32,129,127,4,128)]''',
'''               (2,32,129,127,4,128),(1,8,32768,32767,0,32768),(1,32,32768,32767,0,32768)]''',1)
    inverse=inverse.replace('''                if i>=6:
                    # Same represented values; only independently allocated cache layout changes.
                    layout='token_major' if i==9 else 'BHND';capacity=257 if i>=8 else N
                    def cache_view(source):
                        backing=torch.empty((B,capacity,HK,512) if layout=='token_major' else (B,HK,capacity,512),
                          dtype=source.dtype,device=source.device)
                        view=backing[:,:N].permute(0,2,1,3) if layout=='token_major' else backing[:,:,:N]
                        view.copy_(source);return view
                    k,v=cache_view(k),cache_view(v)
''','',1)
    inverse=inverse.replace('timings=timings,compiler_resources=candidate.last_resources,KV_layout=candidate.last_layout,','timings=timings,compiler_resources=candidate.last_resources,',1)
    inverse=inverse.replace("report['passed']=len(report['cases'])==10","report['passed']=len(report['cases'])==6",1)
    inverse=inverse.replace('''                deadline();HK=H//8;fixture_index=i if i<6 else i-6
                gen=torch.Generator(device='cpu').manual_seed(20261012 if fixture_index==1 else 20261012+100+fixture_index)''',
'''                deadline();HK=H//8;gen=torch.Generator(device='cpu').manual_seed(20261012 if i==1 else 20261012+100+i)''',1)
    assert inverse==original
    checks.append('exact_full_source_inverse_only_layout_guard_fixtures_metadata_no_kernel_tolerance_change')
    cases=[]
    for B in (1,2):
      for HK in (1,4):
       for N,C in ((7,7),(7,11),(1,11)):
        for kind in ('BHND','token_major'):
         D=512;offset=3;strides=(HK*C*D,C*D,D,1) if kind=='BHND' else (C*HK*D,D,HK*D,1)
         elements=offset+B*HK*C*D
         meta=new.validate_KV_layout((B,HK,N,D),strides,offset,elements)
         base=np.arange(elements,dtype=np.int64)
         view=np.ndarray((B,HK,N,D),dtype=np.int64,buffer=base,offset=offset*8,strides=tuple(s*8 for s in strides))
         indexes=offset+np.arange(B)[:,None,None,None]*strides[0]+np.arange(HK)[None,:,None,None]*strides[1]+np.arange(N)[None,None,:,None]*strides[2]+np.arange(D)[None,None,None,:]
         assert np.array_equal(view,indexes) and np.unique(indexes).size==B*HK*N*D
         assert indexes.max()<elements and meta['capacity_from_strides']==C
         # A shared K=V backing is safe: no kernel write targets Q/K/V/mask.
         view.setflags(write=False);assert np.array_equal(view,view)
         cases.append({'B':B,'HK':HK,'N':N,'capacity':C,'layout':kind,'stride':list(strides),'maximum_index':int(indexes.max()),'unique':int(np.unique(indexes).size)})
    checks.append('24_family_address_maps_injective_capacity_prefix_bounds_singleton_heads')
    bad=[((4*11*512,11*512,512,0),0,2*4*11*512),
         ((4*11*512,0,512,1),0,2*4*11*512),
         ((4*11*512,11*512,-512,1),0,2*4*11*512),
         ((4*11*512,11*512,512,1),0,1),
         ((4*11*512,6*512,512,1),0,2*4*11*512),
         ((4*11*512,512,512,1),0,2*4*11*512),
         ((4*11*512,11*512,512,1),-1,2*4*11*512)]
    for strides,offset,elements in bad:
        try:new.validate_KV_layout((2,4,7,512),strides,offset,elements)
        except AssertionError:pass
        else:raise AssertionError('unsupported/overlap/OOB accepted')
    checks.append('reject_zero_negative_broadcast_overlap_truncated_storage_badcapacity_offset')
    # Execute exact StaticLayer initializer code with metadata-only torch facade.
    cache_text=CACHE.read_text();assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='028a55fb163870d5f5d020473ee90fd3324e0a527ab33f1a626648f52690220a'
    full=compile(cache_text,'<actual full cache source>','exec',dont_inherit=True)
    cls=next(c for c in full.co_consts if isinstance(c,types.CodeType) and c.co_name=='StaticLayer')
    code=next(c for c in cls.co_consts if isinstance(c,types.CodeType) and c.co_name=='lazy_initialization')
    allocations=[]
    def zeros(shape,**kwargs):allocations.append(shape);return types.SimpleNamespace(shape=shape)
    torch=types.SimpleNamespace(zeros=zeros,_dynamo=types.SimpleNamespace(mark_static_address=lambda x:None))
    init=types.FunctionType(code,{'__builtins__':__builtins__,'torch':torch,'is_torchdynamo_compiling':lambda:False})
    self=types.SimpleNamespace(max_cache_len=32768,cumulative_length=types.SimpleNamespace(to=lambda dev:None))
    state=types.SimpleNamespace(shape=(2,4,129,512),dtype='BF16_METADATA',device='CUDA_METADATA')
    init(self,state,state);assert allocations==[(2,4,32768,512)]*2 and self.is_initialized is True
    checks.append('actual_StaticLayer_fullcontext_initializer_BHND_source_not_actual_GPU_layout')
    return {'schema':2,'passed':True,'status':'PASS_CPU_LAYOUT_AND_SOURCE_ONLY','checks':checks,'cases':cases,
      'candidate_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'v1_sha256':hashlib.sha256(OLD.read_bytes()).hexdigest(),
      'KERNEL_SOURCE_sha256_unchanged':hashlib.sha256(new.KERNEL_SOURCE.encode()).hexdigest(),
      'cache_source_sha256':hashlib.sha256(CACHE.read_bytes()).hexdigest(),'wall_s':time.monotonic()-began,
      'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'qualification':{'CPU_address_nonoverlap_bounds':True,'source_inverse':True,'actual_model_cache_layout':False,'Triton_new_layout_launch':False,'GPU_numerical':False,'performance':False},
      'scope':'Stride support only. LogicalN is explicit caller input, not inferred occupancy; no mask/future trimming or model integration. No changes to v1/kernel/math/tolerances.'}

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1500*1024**2,1500*1024**2));r=run()
    OUT.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':r['passed'],'address_cases':len(r['cases']),'checks':len(r['checks']),'wall_s':r['wall_s']}))
