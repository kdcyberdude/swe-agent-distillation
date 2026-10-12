"""CPU execution of exact derived collective worker with no framework imports."""
import builtins, contextlib, hashlib, importlib.util, io, json, os, pathlib, resource, sys, time, types
H=pathlib.Path(__file__).parent;P=H/'baseline32k-TP4-current-fabric-worker-v1.py';OUT=H/'baseline32k-TP4-current-fabric-CPUproof-v1.json'

def run():
    began=time.monotonic();spec=importlib.util.spec_from_file_location('private_fabric',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    text=m.ORIGINAL.read_text();assert hashlib.sha256(m.ORIGINAL.read_bytes()).hexdigest()==m.ORIGINAL_SHA
    checks=[];captures=[]
    class Bool:
        def __init__(self,value):self.value=value
        def all(self):return self
        def item(self):return self.value
    class Tensor:
        def __init__(self,n,dtype):self.n=n;self.dtype=dtype;self.value=None
        def fill_(self,v):self.value=v;return self
        def numel(self):return self.n
        def __eq__(self,v):return Bool(self.value==v)
    for dtype,sizes,element in [('BF16',m.BF16_BYTES,2),('FP32',m.FP32_BYTES,4)]:
      source=m.transform(text,dtype)
      assert 'dist.all_reduce(source)' in source and 'timed_repetitions_each_case' in source
      assert 'dist.all_gather_object' not in source
      for rank in range(4):
        state={'initialized':False,'calls':0,'alloc':0,'dtype':dtype}
        def all_reduce(tensor):
            assert tensor.dtype==dtype and state['initialized']
            epoch=round(tensor.value/(rank+1));assert 1<=epoch<=7
            tensor.value=10*epoch;state['calls']+=1
        def initialize(backend,timeout):
            assert backend=='nccl' and timeout.total_seconds()==15;state['initialized']=True
        def destroy():state['initialized']=False
        dist=types.SimpleNamespace(init_process_group=initialize,get_rank=lambda:rank,get_world_size=lambda:4,
          all_reduce=all_reduce,barrier=lambda:None,destroy_process_group=destroy)
        def empty(n,dtype,device):state['alloc']=max(state['alloc'],n*element);return Tensor(n,dtype)
        cuda=types.SimpleNamespace(set_device=lambda r:None,device_count=lambda:4,
          get_device_properties=lambda r:types.SimpleNamespace(uuid=m.UUIDS[r],major=m.SMS[r][0],minor=m.SMS[r][1]),
          can_device_access_peer=lambda i,j:True,synchronize=lambda:None,
          max_memory_allocated=lambda:state['alloc'],max_memory_reserved=lambda:state['alloc'],nccl=types.SimpleNamespace(version=lambda:(0,0,0)))
        torch=types.SimpleNamespace(cuda=cuda,distributed=dist,empty=empty,bfloat16='BF16',float32='FP32',
          device=lambda *a:a,set_num_threads=lambda n:None,__version__='CPU_FACADE',version=types.SimpleNamespace(cuda='CPU_FACADE'))
        def fake_import(name,*args,**kwargs):
            if name in ('torch','torch.distributed'):return torch
            return builtins.__import__(name,*args,**kwargs)
        result={};scope={'__name__':'CPU_private_control','__builtins__':dict(vars(builtins),__import__=fake_import),
          'EXPECTED_SMS':m.SMS,'DTYPE_NAME':dtype,'RANK_RESULT':result,'MAX_ALLOC':m.MAX_ALLOC}
        exec(compile(source,'<actual private source>','exec'),scope)
        scope['SIZES']=sizes;scope['SPEC']={**scope['SPEC'],'collectives':['all_reduce']}
        oldargv=sys.argv;oldenv=os.environ.copy()
        os.environ.update(CUDA_VISIBLE_DEVICES=','.join(m.UUIDS),WORLD_SIZE='4',LOCAL_RANK=str(rank));os.environ.pop('NCCL_P2P_DISABLE',None)
        sys.argv=['private','--execute','--expected-uuids',','.join(m.UUIDS),'--p2p-control','default']
        try:
            with contextlib.redirect_stdout(io.StringIO()):scope['main']()
        finally:
            sys.argv=oldargv;os.environ.clear();os.environ.update(oldenv)
        assert state['calls']==21 and not state['initialized']
        assert [row['actual_global_buffer_bytes'] for row in result['rows']]==list(sizes)
        assert all(row['exact_integer_pattern_passes']==7 and len(row['timings_seconds'])==5 for row in result['rows'])
        captures.append({'rank':rank,'dtype':dtype,'virtual_peak_buffer_bytes':state['alloc'],'calls':state['calls'],'exact_payload_bytes':list(sizes)})
    checks.append('whole_private_source_main_eight_rank_dtype_facades_168_changing_allreduces_exact_bytes')
    checks.append('BF16_actual_B2T31488H5376_payload677117952_no_FP32_size_double')
    assert 677117952==2*31488*5376*2 and 2*677117952<m.MAX_ALLOC
    plan={'root_authorized_once':True,'source_review_passed':True,'dispatch_allowed':True,'boot_id':'CPU_BOOT',
      'issued_unix':100.,'expires_unix':200.,'physical_GPUs':m.PHYSICAL,'GPU_UUIDs':m.UUIDS,'excluded_GPU':6,
      'consumer_seconds':60,'parent_seconds':80,'queue_seconds':90,'diagnostic_only':True,'no_model':True,'no_CPU_tensor_transport':True}
    for rank in range(4):m.validate(plan,rank,'CPU_BOOT',101.)
    negatives=0
    for key,value in [('root_authorized_once',False),('physical_GPUs',[0,1,3,5]),('GPU_UUIDs',list(reversed(m.UUIDS))),
      ('excluded_GPU',5),('consumer_seconds',61),('parent_seconds',81),('queue_seconds',91),('no_model',False),('expires_unix',300.)]:
        bad=dict(plan);bad[key]=value
        try:m.validate(bad,0,'CPU_BOOT',101.)
        except AssertionError:negatives+=1
        else:raise AssertionError('wrong authority accepted')
    checks.append('source_runtime_authority_and_exact_rootingress_negative_guards')
    return {'schema':1,'passed':True,'status':'PASS_CPU_REUSED_SOURCE_AND_METADATA_FACADES_ONLY','checks':checks,
      'rank_dtype_facades':captures,'negative_guards':negatives,'worker_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),
      'retained_original_sha256':m.ORIGINAL_SHA,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'wall_s':time.monotonic()-began,
      'qualification':{'private_source_route_and_CPU_facade':True,'actual4rank_NCCL':False,'actual_direct_transport':False,'GPU_memoryfit_latency':False,'TP4_model_or_MFU':False}}

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3));result=run();assert not OUT.exists()
    OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':True,'checks':len(result['checks']),'wall_s':result['wall_s']}))
