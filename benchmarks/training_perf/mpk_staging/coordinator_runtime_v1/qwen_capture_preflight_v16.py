"""Primary may run in exact image with no GPU; never executed by preparing agent."""
from pathlib import Path
import argparse,ast,hashlib,inspect,json,os,sys
p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);a=p.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only native image probe')
spec=json.loads(a.spec.read_text());sys.path.insert(0,spec['bundle'])
from controller import read_spec
read_spec(a.spec,a.spec_sha256)
import torch
if torch.cuda._initialized:raise RuntimeError('CPU import initialized CUDA')
def denied(name):
    def reject(*args,**kwargs):raise RuntimeError('CPU native observer import attempted CUDA access: '+name)
    return reject
for name in ('_lazy_init','init','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,denied(name))
query_stub_counts={}
def unavailable(name,value):
    def stub(*args,**kwargs):
        query_stub_counts[name]=query_stub_counts.get(name,0)+1
        return value
    return stub
torch.cuda.is_available=unavailable('is_available',False)
torch.cuda.device_count=unavailable('device_count',0)
torch._C._cuda_init=denied('_cuda_init')
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
from vllm import _custom_ops
import worker
actual={k:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for k,m in {'fp8_utils':fp8_utils,'gdn':qwen_gdn_linear_attn,'custom_ops':_custom_ops}.items()}
if actual!=spec['native_source_sha256']:raise ValueError('Exact native image/source differs')
if not callable(worker.NativeMTPGDNObserver.native_capture_arm) or not callable(worker.NativeMTPGDNObserver.native_capture_finish):raise ValueError('Actual observer RPC APIs absent')
print(json.dumps({'completed':True,'spec_sha256':a.spec_sha256,'sourcepins':len(spec['source_sha256']),'native_source_sha256':actual,'native_GDN_signature':str(inspect.signature(_custom_ops.fused_gdn_decode_post_conv_mtp)),'native_FP8_signature':str(inspect.signature(fp8_utils.w8a8_triton_block_scaled_mm)),'CUDA_calls':0,'inert_CPU_query_stub_calls':query_stub_counts,'model_startups':0,'scope':'CPU import/source/signature proof only; no runtime inference/capture evidence'}))
