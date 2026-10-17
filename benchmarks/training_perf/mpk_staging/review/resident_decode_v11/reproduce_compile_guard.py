"""Actual compile-method AST boundary check only, stopped before codegen/imports."""
import ast,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
SOURCE=ROOT/'benchmarks/training_perf/mpk_staging/e2b/resident_decode_v11/patched/python/mirage/mpk/persistent_kernel.py'
class StopBeforeCodegen(Exception):pass
class TensorProtocol:
    def __init__(self,shape,index,address):self.shape=shape;self.device=SimpleNamespace(type='cuda',index=index);self.dtype='INT64';self.address=address
    def is_contiguous(self):return True
    def data_ptr(self):return self.address
    def numel(self):return math.prod(self.shape)
    def element_size(self):return 8

def run():
    tree=ast.parse(SOURCE.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='compile');fn.decorator_list=[]
    def stop():raise StopBeforeCodegen()
    ns=dict(torch=SimpleNamespace(int64='INT64'),get_key_paths=stop)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(SOURCE),'exec'),ns)
    shapes={'token':(1,),'position':(1,),'resident_next_token':(1,),'resident_state':(8,),'resident_output_tokens':(512,),'resident_iteration_trace':(512,4)}
    values={name:TensorProtocol(shape,i%2,100000+i*100000) for i,(name,shape) in enumerate(shapes.items())}
    values['existing_model_cache_alias']=values['resident_next_token']
    runtime=SimpleNamespace(_is_compiled=False,mode='onepass',world_size=1,target_cc=120,use_nvshmem=False,profiler_tensor=None,spec_decode_config=None,max_num_batched_requests=1,max_num_batched_tokens=1,max_seq_length=32768,_model_tensors=values)
    try:ns['compile'](runtime,resident_greedy=True)
    except StopBeforeCodegen:pass
    else:raise AssertionError('Expected stop before real codegen')
    assert runtime._e2b_resident_greedy is True
    return dict(CPU_only=True,Torch_imports=0,CUDA_imports=0,actual_compile_guards_accepted_mixed_devices=[0,1],existing_noncontrol_model_alias_not_checked=True,scope='Actual staged compile AST executed with stdlib metadata protocols, stopped before codegen or CUDA',source_sha256={str(SOURCE):hashlib.sha256(SOURCE.read_bytes()).hexdigest(),str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
if __name__=='__main__':
    result=run();p=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/review/resident_decode_v11/compile_guard_reproduction.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
