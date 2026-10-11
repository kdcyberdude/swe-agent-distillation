"""Same represented row: original C norm, native-IR proxy and stock HF endpoint."""
import ast
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SITE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
IR=SITE/'vllm/ir/ops/layernorm.py'
HF=SITE/'transformers/models/gemma4/modeling_gemma4.py'
ENDPOINTS=('original_C','native_IR_proxy','stock_HF')
U=2**-8
POLICY=dict(shape=[1,5376],represented_dtype='BF16',epsilon=1e-6,direct_scale=True,
    FP32_accumulation_allowance=1e-3,relative_tolerances=dict(original_C=U+1e-3,
        native_IR_proxy=2*U+U*U+1e-3,stock_HF=U+1e-3),absolute_tolerance=1e-30,
    tolerance_basis='One or two BF16 rounding stages, u=2^-8, plus conservative FP32 reduction allowance for5376 elements. Reference is the same represented row/directscale in CPUFP64; FP32oracle and ULP distributions retained separately.',
    original_q_gate_unchanged=True,native_compiled_body_endpoint_measured=False,
    no_grad=True,backward_steps=0,optimizer_steps=0,new_rollouts=0,wholemodel_qualified=False)
def extract(path,name,namespace):
    node=next(x for x in ast.parse(path.read_text()).body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name)
    node.decorator_list=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path)+':retained_endpoint','exec'),namespace)
    return namespace[name]
def codec(torch,fixture):
    raw=bytes.fromhex(fixture['BF16_input_hex']);scale=fixture['direct_BF16_scale_vectors']['input_layernorm.weight']
    weights=bytes.fromhex(scale['BF16_hex'])
    if len(raw)!=10752 or len(weights)!=10752 or hashlib.sha256(raw).hexdigest()!=fixture['BF16_input_sha256'] or hashlib.sha256(weights).hexdigest()!=scale['sha256']:
        raise ValueError('Exact retained BF16 input and directscale')
    x=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).clone().reshape(1,5376)
    w=torch.frombuffer(bytearray(weights),dtype=torch.bfloat16).clone()
    return x,w
def references(torch,x,w):
    if x.device.type!='cpu' or w.device.type!='cpu':raise ValueError('Higherprecision operation reference stays on CPU')
    reference64=x.double()*(x.double().square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.double()
    reference32=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*w.float()
    return reference64,reference32
def summary(torch,value,reference,rtol):
    error=(value.double()-reference.double()).abs().reshape(-1);relative_limit=reference.double().abs().reshape(-1)*rtol+POLICY['absolute_tolerance']
    outliers=(error>relative_limit).nonzero().reshape(-1);ranked=error.argsort(descending=True)
    return dict(relative_L2=float(error.norm()/reference.double().norm()),mean_abs=float(error.mean()),max_abs=float(error.max()),
        declared_relative_tolerance=rtol,outliers=int(outliers.numel()),finite=bool(torch.isfinite(value).all()),
        top_outliers=[dict(dimension=int(i),value=float(value.reshape(-1)[i]),reference=float(reference.reshape(-1)[i]),absolute_error=float(error[i]),limit=float(relative_limit[i])) for i in ranked[:8]])
def run(torch,fixture,*,enabled=False):
    if enabled is not True or torch.is_grad_enabled():raise ValueError('Root-admitted no-grad endpoint diagnostic only')
    x,w=codec(torch,fixture);reference64,reference32=references(torch,x,w)
    x,w=x.cuda(),w.cuda();before=(x._version,w._version)
    hf=extract(HF,'Gemma4RMSNorm',dict(torch=torch,nn=torch.nn))(5376,eps=1e-6).to(device=x.device,dtype=torch.bfloat16)
    hf.weight.data.copy_(w)
    native=extract(IR,'rms_norm',dict(torch=torch,Tensor=object))
    from vllm import _custom_ops  # Registers the same original factory25 C endpoint.
    current=torch.empty_like(x);torch.ops._C.rms_norm(current,x,w,1e-6)
    outputs=dict(original_C=current,native_IR_proxy=native(x,w,1e-6),stock_HF=hf(x))
    torch.cuda.synchronize(x.device)
    rows={};raw_outputs={}
    for name,value in outputs.items():
        cpu=value.detach().cpu();raw=cpu.contiguous().view(torch.uint8).numpy().tobytes()
        rows[name]=dict(vs_CPU_FP64_reference=summary(torch,cpu,reference64,POLICY['relative_tolerances'][name]),
            vs_FP32_oracle=summary(torch,cpu,reference32,POLICY['relative_tolerances'][name]),
            output_BF16_sha256=hashlib.sha256(raw).hexdigest(),shape=list(cpu.shape),dtype=str(cpu.dtype))
        raw_outputs[name]=raw.hex()
    if before!=(x._version,w._version):raise ValueError('Norm endpoint mutated represented input or scale')
    return dict(endpoints=rows,BF16_output_hex=raw_outputs,policy=POLICY,endpoint_screen_pass=all(row['vs_CPU_FP64_reference']['finite'] and row['vs_CPU_FP64_reference']['outliers']==0 for row in rows.values()),
        original_C_equals_stock_HF_elements=int((outputs['original_C']==outputs['stock_HF']).sum()),
        original_C_equals_native_IR_elements=int((outputs['original_C']==outputs['native_IR_proxy']).sum()),
        FP32_oracle_vs_CPU_FP64=summary(torch,reference32,reference64,POLICY['FP32_accumulation_allowance']),
        GPU_FP64_operations=0,native_actual_pre_QKV_input_measured=False,native_compiled_norm_output_measured=False,
        wholemodel_q_cause_proved=False,derivative_qualified=False,training_quality_qualified=False,useful_MFU=None)
if __name__=='__main__':print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
