"""Default-off private registered B1 base+epilogue; native shrink and fallback."""
import hashlib
import inspect
from pathlib import Path
import sys
from types import ModuleType

HERE=Path(__file__).resolve().parent
CANDIDATE=HERE/'e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-candidate-v1.py'
CANDIDATE_SHA='d2fefabfaa5d2309342c87f788dd8133b47995cbde1f19fc12265d13e0db6b0a'
NAMESPACE='vllm_e2b_B1_base_epilogue_actor_v1'
OP='linear'
WITNESS_CAP=128*2**20
_ACTIVE=None

def require(value,message):
    if not value:raise ValueError(message)

def case_for(layer,x,bias,kind,cases):
    base=layer.base_layer if kind=='lora' else layer
    if bias is not None or getattr(base,'tp_size',None)!=1:return None
    if type(base.quant_method).__name__!='UnquantizedLinearMethod':return None
    if tuple(x.shape)!=(1,base.weight.shape[1]) or str(x.dtype)!='torch.bfloat16':return None
    if x.device.type!='cuda' or x.device.index!=0 or not x.is_contiguous() or not base.weight.is_contiguous():return None
    if str(base.weight.dtype)!='torch.bfloat16' or base.weight.device!=x.device:return None
    prefix=base.prefix
    if kind=='lora':
        if getattr(layer,'_enable_aux_cuda_stream',True) or layer.lora_config.fully_sharded_loras:return None
        if type(layer).__name__ not in ('ColumnParallelLinearWithLoRA','MergedQKVParallelLinearWithLoRA'):return None
        if not prefix.endswith(('.self_attn.q_proj','.self_attn.qkv_proj')):return None
        widths=tuple(layer.output_slices)
        if not (len(layer.lora_a_stacked)==len(layer.lora_b_stacked)==len(widths)):return None
        for a,b,n in zip(layer.lora_a_stacked,layer.lora_b_stacked,widths):
            if not (tuple(a.shape[1:])==(1,32,x.shape[1]) and tuple(b.shape[1:])==(1,n,32)
                and a.shape[0]==b.shape[0] and 1<=a.shape[0]<=2 and a.is_contiguous() and b.is_contiguous()
                and str(a.dtype)==str(b.dtype)=='torch.bfloat16' and a.device==b.device==x.device):return None
    else:
        if type(base).__name__ not in ('MergedColumnParallelLinear','RowParallelLinear'):return None
        if not prefix.endswith(('.mlp.gate_up_proj','.mlp.down_proj')):return None
        widths=tuple(base.output_sizes) if prefix.endswith('.gate_up_proj') else (base.weight.shape[0],)
    return next((case for case in cases if case[1]==x.shape[1] and tuple(case[2])==widths
        and sum(widths)==base.weight.shape[0] and any(case[3])==(kind=='lora')),None)

def install(runner_class,linear,base_lora,native,*,enabled=False,capability=None,capture_operands=False):
    global _ACTIVE
    require(type(enabled) is type(capture_operands) is bool,'Explicit immutable actor phase')
    if not enabled:return None
    require(capability==(12,0) and _ACTIVE is None,'One SM120 fresh-process binding')
    raw=CANDIDATE.read_bytes();require(hashlib.sha256(raw).hexdigest()==CANDIDATE_SHA,'Exact operation-qualified candidate source')
    candidate=ModuleType('_e2b_B1_actor_frozen_candidate_v1');candidate.__file__=str(CANDIDATE)
    sys.modules[candidate.__name__]=candidate;exec(compile(raw,str(CANDIDATE),'exec'),vars(candidate))
    torch=native.torch
    fused=candidate.make(native._lora_expand,enabled=True,capability=capability)
    original_sync=base_lora.BaseLinearLayerWithLoRA._apply_sync
    original_apply=linear.UnquantizedLinearMethod.apply
    original_load=runner_class.load_model
    require(original_sync.__globals__ is vars(base_lora) and original_apply.__globals__ is vars(linear),
        'Actual installed base/LoRA function origins')
    installed=HERE.parents[2]/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    require(Path(linear.__file__).resolve()==installed/'model_executor/layers/linear.py'
        and Path(base_lora.__file__).resolve()==installed/'lora/layers/base_linear.py'
        and Path(inspect.unwrap(original_load).__globals__['__file__']).resolve()==installed/'v1/worker/gpu_model_runner.py',
        'Actual installed module origins; coherent native and private compiler namespaces')
    require(linear.envs.VLLM_BATCH_INVARIANT is False,'This operation screen preserves the native auto-GEMM contract')
    layers={};states={};counts=dict(eligible_calls=0,native_fallback_calls=0,lora_calls=0,base_only_calls=0)
    retained_bytes=0
    def fallback(row,x,bias):
        counts['native_fallback_calls']+=1
        return original_sync(row['layer'],x,bias) if row['kind']=='lora' else original_apply(row['method'],row['layer'],x,bias)
    def implementation(x,key):
        row=layers[key];layer=row['layer'];kind=row['kind'];base=layer.base_layer if kind=='lora' else layer
        case=case_for(layer,x,None,kind,candidate.CASES)
        if case is None:return fallback(row,x,None)
        scratch=packed=None;meta=None
        if kind=='lora':
            meta=layer.punica_wrapper.token_mapping_meta.meta_args(1,layer.lora_config.specialize_active_lora)
            # This CPU flag is already consumed inside native shrink/expand; no CUDA scalar read.
            if meta[5].item():return fallback(row,x,None)
            scratch=torch.empty((len(case[2]),1,32),dtype=torch.float32,device=x.device)
            layer.punica_wrapper.add_shrink(scratch,x,layer.lora_a_stacked,1.0)
            # Pack current policy contents on the GPU EVERY call, then route using the actual device slot.
            slots=torch.cat([weight[:,0] for weight in layer.lora_b_stacked],dim=1)
            packed=torch.index_select(slots,0,meta[0].to(torch.int64)).reshape(sum(case[2]),32)
        output=torch.empty((1,sum(case[2])),dtype=torch.bfloat16,device=x.device)
        fused(case,x,base.weight,scratch,packed,output)
        counts['eligible_calls']+=1;counts['lora_calls' if kind=='lora' else 'base_only_calls']+=1
        if capture_operands:
            state=states[key]
            state['x'].copy_(x);state['output'].copy_(output)
            if kind=='lora':
                state['scratch'].copy_(scratch);state['packed'].copy_(packed)
                for dest,source in zip(state['B'],layer.lora_b_stacked):dest.copy_(source)
                for dest,source in zip(state['meta'],meta[:5]):dest.copy_(source)
                state['active_cpu'].copy_(meta[6])
            state['ordinal'].add_(1)
        return output
    library=torch.library.Library(NAMESPACE,'DEF')
    library.define('linear(Tensor x, str key) -> Tensor')
    library.impl(OP,implementation,dispatch_key='CUDA')
    def fake(x,key):return x.new_empty((x.shape[0],layers[key]['base'].weight.shape[0]))
    torch.library.register_fake(NAMESPACE+'::'+OP)(fake)
    operation=getattr(getattr(torch.ops,NAMESPACE),OP)
    def register(runner):
        nonlocal retained_bytes
        for _,layer in runner.model.named_modules():
            if isinstance(layer,base_lora.BaseLinearLayerWithLoRA):kind='lora';base=layer.base_layer
            elif hasattr(layer,'quant_method') and type(layer.quant_method) is linear.UnquantizedLinearMethod:kind='base';base=layer
            else:continue
            if type(base.quant_method) is not linear.UnquantizedLinearMethod:continue
            # Only installed source-derived shapes are considered; actual tensors gate every operation.
            prefix=base.prefix
            if not (prefix.endswith(('.self_attn.q_proj','.self_attn.qkv_proj')) if kind=='lora'
                else prefix.endswith(('.mlp.gate_up_proj','.mlp.down_proj'))):continue
            require(prefix not in layers,'One actual projection per prefix')
            layers[prefix]=dict(layer=layer,base=base,kind=kind,method=base.quant_method)
            if not capture_operands:continue
            x=torch.empty((1,base.weight.shape[1]),dtype=torch.bfloat16,device=base.weight.device)
            case=case_for(layer,x,None,kind,candidate.CASES)
            if case is None:continue
            state=dict(x=x,output=torch.empty((1,sum(case[2])),dtype=torch.bfloat16,device=x.device),
                ordinal=torch.zeros((),dtype=torch.int64,device=x.device),baseline=None,case=case,weight=base.weight)
            if kind=='lora':
                meta=layer.punica_wrapper.token_mapping_meta.meta_args(1,layer.lora_config.specialize_active_lora)
                state.update(scratch=torch.empty((len(case[2]),1,32),dtype=torch.float32,device=x.device),
                    packed=torch.empty((sum(case[2]),32),dtype=torch.bfloat16,device=x.device),
                    B=[torch.empty_like(weight) for weight in layer.lora_b_stacked],
                    meta=[torch.empty_like(tensor) for tensor in meta[:5]],active_cpu=torch.empty_like(meta[6]))
            tensors=[v for v in state.values() if isinstance(v,torch.Tensor)]+state.get('B',[])+state.get('meta',[])
            retained_bytes+=sum(t.numel()*t.element_size() for t in tensors if t is not base.weight)
            require(retained_bytes<=WITNESS_CAP,'128MiB represented operand witness allocation; fail without truncation')
            states[prefix]=state
        require(layers,'Actual model load produced eligible projection candidates')
    def load_model(runner,*args,**kwargs):
        result=original_load(runner,*args,**kwargs);register(runner);return result
    def sync(layer,x,bias=None):
        key=layer.base_layer.prefix
        if key not in layers or case_for(layer,x,bias,'lora',candidate.CASES) is None:return original_sync(layer,x,bias)
        return operation(x,key)
    def apply(method,layer,x,bias=None):
        key=layer.prefix
        if key not in layers or layers[key]['kind']!='base' or case_for(layer,x,bias,'base',candidate.CASES) is None:
            return original_apply(method,layer,x,bias)
        return operation(x,key)
    runner_class.load_model=load_model;base_lora.BaseLinearLayerWithLoRA._apply_sync=sync;linear.UnquantizedLinearMethod.apply=apply
    _ACTIVE=dict(library=library,operation=operation,candidate=candidate,native=native,torch=torch,
        layers=layers,states=states,counts=counts,capture_operands=capture_operands,
        original_sync=original_sync,original_apply=original_apply,original_load=original_load,
        retirement='Process-private classes/Library/witness tensors retained until owned actor process exits',
        counter_scope='Python CUDA implementations during warmup/compile/capture; GPU replay ordinal only in diagnostic phase')
    return _ACTIVE

def arm_before_capture(runner_class=None,native=None,punica=None,*,enabled=False,capability_read=None,capture_operands=False):
    if not enabled:return None
    require(callable(capability_read),'Admitted post-device capability read')
    original=runner_class.__init__
    def constructor(runner,*args,**kwargs):
        try:
            from vllm.model_executor.layers import linear
            from vllm.lora.layers import base_linear
            active=install(runner_class,linear,base_linear,native,enabled=True,
                capability=capability_read(),capture_operands=capture_operands)
            result=original(runner,*args,**kwargs);runner._e2b_expand_binding=active;return result
        finally:runner_class.__init__=original
    runner_class.__init__=constructor
    return original

def baseline():
    if _ACTIVE is None or not _ACTIVE['capture_operands']:return
    torch=_ACTIVE['torch'];torch.cuda.synchronize()
    for state in _ACTIVE['states'].values():state['baseline']=int(state['ordinal'].item())

def numerical_gate():
    if _ACTIVE is None or not _ACTIVE['capture_operands']:return None
    torch=_ACTIVE['torch'];torch.cuda.synchronize();reports=[]
    previous=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=False
    try:
        for key,state in _ACTIVE['states'].items():
            ordinal=int(state['ordinal'].item());require(state['baseline'] is not None,'Original pre-request head baseline required')
            if ordinal==state['baseline']:continue
            require(ordinal>state['baseline'],'Actual GPU replay ordinal advances after request; capture dummy is insufficient')
            case=state['case'];x=state['x'];w=state['weight'];candidate=state['output'];k=case[1]
            base=torch.nn.functional.linear(x.float(),w.float());base_abs=torch.nn.functional.linear(x.float().abs(),w.float().abs())
            native=_ACTIVE['layers'][key]['base'].quant_method._gemm_impl(_ACTIVE['layers'][key]['base'],x,w,None)
            if any(case[3]):
                scratch=state['scratch'];packed=state['packed']
                # Unequal Q/K/V widths require independent slices, preserving the native order.
                adapter=torch.cat([scratch[i,0].bfloat16().float()@part.float().T for i,part in enumerate(packed.split(case[2]))]).unsqueeze(0)
                adapter_abs=torch.cat([scratch[i,0].bfloat16().float().abs()@part.float().abs().T for i,part in enumerate(packed.split(case[2]))]).unsqueeze(0)
                flag=torch.tensor([False],dtype=torch.bool,device='cpu')
                _ACTIVE['native']._lora_expand(scratch,state['B'],native,*state['meta'],flag,state['active_cpu'],offset_start=0,add_inputs=True)
            else:adapter=torch.zeros_like(base);adapter_abs=torch.zeros_like(base)
            exact=base+adapter;u=2**-8;e=2**-24
            bound=(2*u+u*u)*(base.abs()+adapter.abs())+(1+u)**2*(2*k*e/(1-k*e)*base_abs+2*32*e/(1-32*e)*adapter_abs)+2**-132
            arms={}
            for name,value in (('native',native),('candidate',candidate)):
                delta=(value.float()-exact).abs();ratio=delta/bound.clamp_min(torch.finfo(torch.float32).tiny)
                require(torch.isfinite(value).all().item() and torch.isfinite(bound).all().item() and (delta<=bound).all().item(),
                    'Predeclared represented-input BF16/FP32 conditioning bound: '+key+'/'+name)
                arms[name]=dict(max_abs=delta.max().item(),rms_abs=delta.square().mean().sqrt().item(),
                    max_bound_ratio=ratio.max().item(),outliers=(delta>bound).sum().item(),
                    bound_ratio_p50_p95_p99=torch.quantile(ratio.flatten(),torch.tensor([.5,.95,.99],device=x.device)).tolist())
            reports.append(dict(projection=key,case=case[0],GPU_replay_ordinal_delta=ordinal-state['baseline'],
                represented_operands_copied_inside_actual_graph=True,errors=arms,exact_pair_unequal=(native!=candidate).sum().item()))
        require(reports,'No actual graph B1 represented operands were witnessed')
        return dict(passed=True,scope='Affected base+epilogue on actual post-request represented operands; native shrink unchanged',
            reports=reports,native_and_candidate_same_operands=True,FP32_reference_TF32=False,
            bound_declared_before_arrays=True,diagnostic_observer_overhead=True,actor_performance_qualified=False,
            sampler_quality_qualified=False,whole_cycle_qualified=False)
    finally:torch.backends.cuda.matmul.allow_tf32=previous

if __name__=='__main__':print('Default off: no installation, model, framework or GPU call')
