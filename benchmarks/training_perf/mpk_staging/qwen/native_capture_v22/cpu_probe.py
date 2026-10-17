"""Primary-run pinned-image CPU import only. Never executed by preparing agent."""
import argparse,hashlib,inspect,json,os,sys
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);parser.add_argument('--spec-sha256',required=True);args=parser.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Explicit CPU-only visibility required')
spec=json.loads(Path(args.spec).read_text());sys.path.insert(0,spec['bundle'])
from controller import read_spec
read_spec(args.spec,args.spec_sha256)
import torch
if torch.cuda._initialized:raise RuntimeError('Unexpected CUDA initialization')
def no_init(*a,**k):raise RuntimeError('CUDA init forbidden in CPU import')
def no_lazy(*a,**k):raise RuntimeError('CUDA lazy-init forbidden in CPU import')
def no_current(*a,**k):raise RuntimeError('CUDA current-device query forbidden')
def no_properties(*a,**k):raise RuntimeError('CUDA properties query forbidden')
def no_capability(*a,**k):raise RuntimeError('CUDA capability query forbidden')
def no_set(*a,**k):raise RuntimeError('CUDA device mutation forbidden')
def unavailable():return False
def zero_devices():return 0
torch.cuda.init=no_init;torch.cuda._lazy_init=no_lazy;torch.cuda.current_device=no_current;torch.cuda.get_device_properties=no_properties;torch.cuda.get_device_capability=no_capability;torch.cuda.set_device=no_set;torch.cuda.is_available=unavailable;torch.cuda.device_count=zero_devices;torch._C._cuda_init=no_init
import worker
from mtp_metrics import validate_snapshots
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
from vllm import _custom_ops
sources={name:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for name,module in {'fp8_utils':fp8_utils,'gdn':qwen_gdn_linear_attn,'custom_ops':_custom_ops}.items()}
if sources!=spec['native_source_sha256']:raise ValueError('Native image source mismatch')
print(json.dumps({'completed':True,'CUDA_queries':0,'CUDA_initializations':0,'model_startups':0,'spec_sha256':args.spec_sha256,'source_pins':len(spec['source_sha256']),'native_source_sha256':sources,'GDN_signature':str(inspect.signature(_custom_ops.fused_gdn_decode_post_conv_mtp)),'FP8_signature':str(inspect.signature(fp8_utils.w8a8_triton_block_scaled_mm))}))
