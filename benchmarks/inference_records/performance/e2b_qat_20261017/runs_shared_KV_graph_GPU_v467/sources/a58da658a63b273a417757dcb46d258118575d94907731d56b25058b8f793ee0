import ast, json, sys, math
from pathlib import Path
from types import SimpleNamespace as N
sys.path.insert(0, '/code')
import torch
from vllm.config import CompilationConfig
from inference_adk_qat_mtp_phase import SIZES, COUNT, CAP
x=CompilationConfig(cudagraph_capture_sizes=SIZES,max_cudagraph_capture_size=COUNT*5)
assert x.cudagraph_capture_sizes==SIZES and x.max_cudagraph_capture_size==120
assert COUNT==24 and CAP==128 and not torch.cuda.is_initialized()
source=Path('/records/kv_cache_utils.py').read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='get_max_concurrency_for_kv_cache_config')
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
ns={'cdiv': lambda a,b:(a+b-1)//b}
exec(compile(ast.fix_missing_locations(module),'<exact native capacity>','exec'),ns)
f=ns[node.name]
def group(need,host=False):
    return N(host_resident=host,kv_cache_spec=N(max_memory_usage_bytes=lambda c:need, page_size_bytes=1))
shared=N(num_blocks=100,kv_cache_groups=[group(10),group(15)])
assert f(None,shared)==4 # one common pool, both group requirements consume it
host=N(num_blocks=100,hisparse_host_num_blocks=15,kv_cache_groups=[group(10),group(5,True)])
assert f(None,host)==3
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,batch=COUNT,capture_sizes=SIZES,max_size=x.max_cudagraph_capture_size,exact_native_capacity_shared_pool=True,exact_native_capacity_host_limit=True,CUDA_initialized=False)))
