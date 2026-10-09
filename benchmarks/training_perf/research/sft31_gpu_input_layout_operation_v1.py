"""Prepared-only exact GPU-layout operation gate; no full training or live edits."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from types import MethodType,ModuleType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ADAPTERS=ROOT/'grpo_workstation_lab/adapters'
BASE=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct'
NATIVE=ADAPTERS/'qat_actor_native_marlin_linear_v4.py'
PROTOTYPE=HERE/'sft31_gpu_input_layout_v1.py'
PLAN=HERE/'sft31-gpu-input-layout-operation-v1-plan.json'
UUID='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def require(value,message):
    if not value:raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def load_native(name):
    module=ModuleType(name);module.__file__=str(NATIVE);sys.modules[name]=module
    exec(compile(NATIVE.read_text(),str(NATIVE),'exec'),module.__dict__)
    module.disable_native_marlin_cpu_mirror();module.enable_native_marlin_cpu_input_layout_cache()
    return module


def load_prototype():
    spec=importlib.util.spec_from_file_location('gpu_rowmajor_layout',PROTOTYPE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def metadata_groups():
    import torch
    import qat_bf16_recomputed_policy_v25 as factory
    from qat_recomputed_mlp_policy_v1 import RecomputedMLP
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    full=factory.make_policy(BASE)
    mlp=full.text_model.layers[4].mlp
    require(type(mlp) is RecomputedMLP and mlp._original_forward is Gemma4TextMLP.forward,'Original chunked MLP changed')
    local=full.text_model.layers[4].self_attn
    global_attention=full.text_model.layers[5].self_attn
    require(global_attention.v_proj is None,'Full attention no longer shares K as V')
    def frozen(projection):
        value=getattr(projection,'base_layer',projection)
        require(type(value) is torch.nn.Linear and hasattr(value,'_actor_native_marlin_spec'),
            'Only the actual frozen native base projection is admitted')
        return value
    class Projections(torch.nn.Module):
        def __init__(self,pairs):super().__init__();self.projections=torch.nn.ModuleDict(pairs)
        def forward(self,inputs):return torch.cat([module(inputs) for module in self.projections.values()],dim=-1)
    groups=[('mlp_layer4',mlp),('local_qkv_frozen_base_layer4',Projections({name:frozen(getattr(local,name)) for name in ('q_proj','k_proj','v_proj')})),
            ('global_qk_frozen_base_layer5',Projections({name:frozen(getattr(global_attention,name)) for name in ('q_proj','k_proj')}))]
    require(mlp.gate_proj._actor_native_marlin_spec['group_shape']==(43008,5376),'Actual gate/up group changed')
    require(groups[2][1].projections['q_proj']._actor_native_marlin_spec['group_stems'][-1].endswith('k_proj'),'Repeated K group changed')
    del full
    return groups


def specs(module):
    return [(part,part._actor_native_marlin_spec) for part in module.modules() if hasattr(part,'_actor_native_marlin_spec')]


def unique_specs(module):
    return list({tuple(spec['group_stems']):spec for _,spec in specs(module)}.values())


def bind(module,native):
    for part,_ in specs(module):part.forward=MethodType(native._native_linear_forward,part)


def cache_state(native,handler):
    return {'native':native.cache_readout(),'rowmajor':handler.readout() if handler else None}


def counter_delta(before,after):
    return {k:after[k]-before[k] for k in before if type(before[k]) is int and type(after.get(k)) is int}


def main(args):
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'plan':str(PLAN)}));return
    plan=json.loads(PLAN.read_text())
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID,'Only physicalGPU2 admitted')
    for path,h in plan['source_sha256'].items():require(sha(path)==h,'Source changed: '+path)
    checkpoint=BASE/'model.safetensors';identity=plan['checkpoint_identity'];stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==identity['stat'],'Checkpoint stat changed before setup')
    with checkpoint.open('rb') as stream:
        count=int.from_bytes(stream.read(8),'little')
        require(0<count<=16*1024**2 and hashlib.sha256(stream.read(count)).hexdigest()==identity['header_sha256'],'Checkpoint header changed')
    import torch
    import psutil
    import pynvml as nvml
    from safetensors import safe_open
    from safetensors.torch import save_file
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    sys.path[:0]=[str(ADAPTERS),str(ROOT/'benchmarks')]
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=False)
    stop=threading.Event();began=time.monotonic();peaks={'RSS':0,'NVML_total':0}
    nvml.nvmlInit();handle=nvml.nvmlDeviceGetHandleByUUID(UUID);process=psutil.Process()
    baseline=nvml.nvmlDeviceGetMemoryInfo(handle).used
    def guard():
        while not stop.wait(.05):
            peaks['RSS']=max(peaks['RSS'],process.memory_info().rss)
            peaks['NVML_total']=max(peaks['NVML_total'],nvml.nvmlDeviceGetMemoryInfo(handle).used)
            if peaks['RSS']>8*1024**3 or peaks['NVML_total']>4*1024**3 or time.monotonic()-began>75:os._exit(87)
    guardian=threading.Thread(target=guard,daemon=True);guardian.start()
    prototype=load_prototype()
    metadata=metadata_groups()
    scheme=QuantizationConfig.model_validate(json.loads((BASE/'config.json').read_text())['quantization_config']).config_groups['group_0']
    records=[];timings=[];early_stop=False
    for group_index,(group,meta) in enumerate(metadata):
        a,b=load_native('layout_control_'+group),load_native('layout_candidate_'+group)
        handler=prototype.install(b)
        natives={'control':a,'candidate':b};handlers={'control':None,'candidate':handler}
        modules={'control':copy.deepcopy(meta),'candidate':copy.deepcopy(meta)}
        with safe_open(BASE/'model.safetensors',framework='pt',device='cpu') as reader:
            for part,spec in specs(meta):
                state={key:reader.get_tensor(spec['stem']+'.'+key) for key in ('weight_packed','weight_scale','weight_shape')}
                dense=PackedQuantizationCompressor.decompress(state,scheme)['weight'].to(dtype=torch.bfloat16,device='cuda')
                for module in modules.values():
                    target=next(p for p,s in specs(module) if s['stem']==spec['stem'])
                    target.weight=torch.nn.Parameter(dense,requires_grad=False)
                del state,dense
        for arm,module in modules.items():bind(module,natives[arm])
        del part,spec,target,module
        prepared_arrays={arm:{} for arm in natives};layout_checks=[]
        for spec in unique_specs(meta):
            prepared={arm:native._native_prepared(spec,torch.device('cuda',0)) for arm,native in natives.items()}
            require(all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in zip(prepared['control'],prepared['candidate'],strict=True)),
                'Final original Marlin prepared q/scales bytes changed')
            key=spec['group_stems'][0].rsplit('.',1)[-1]
            for arm,pair in prepared.items():
                for label,value in zip(('q','scales'),pair,strict=True):prepared_arrays[arm][key+'.'+label]=value.cpu().contiguous()
            layout_checks.append({'group_stems':list(spec['group_stems']),'group_shape':list(spec['group_shape']),
                'final_prepared_q_scales_byte_exact':True,'ordered_group_input_bytes':spec['group_shape'][0]*spec['group_shape'][1]*9//16,
                'unique_checkpoint_input_bytes':sum(reader_shape[0]*reader_shape[1]*9//16 for reader_shape in
                    [next(s['shape'] for _,s in specs(meta) if s['stem']==stem) for stem in dict.fromkeys(spec['group_stems'])])})
            del prepared,pair,value
        for arm,arrays in prepared_arrays.items():save_file(arrays,str(args.output/(group+'-'+arm+'-prepared.safetensors')))
        del prepared_arrays,arrays
        group_record={'group':group,'layout_checks':layout_checks,'numerical':[],'ABBA_blocks':[]}
        def inputs_for(tokens):
            generator=torch.Generator(device='cpu').manual_seed(1903+group_index*100+tokens)
            x=(torch.randn((1,tokens,5376),generator=generator)*.25).to(dtype=torch.bfloat16,device='cuda')
            with torch.no_grad():shape=modules['control'](x).shape
            incoming=(torch.randn(tuple(shape),generator=generator)*.01).to(dtype=torch.bfloat16,device='cuda')
            return x,incoming
        def operation(arm,x,incoming):
            leaf=x.detach().clone().requires_grad_(True)
            value=modules[arm](leaf);value.backward(incoming)
            return value.detach(),leaf.grad.detach()
        # Both target geometries are qualified before any timing early stop.
        for tokens in (1024,2047):
            x,incoming=inputs_for(tokens)
            actual={}
            for arm in natives:
                value,gradient=operation(arm,x,incoming);torch.cuda.synchronize()
                require(torch.isfinite(value).all() and torch.isfinite(gradient).all(),'Nonfinite affected operation')
                actual[arm]={'output':value.cpu().contiguous(),'input_vjp':gradient.cpu().contiguous()}
                save_file(actual[arm],str(args.output/f'{group}-T{tokens}-{arm}-numeric.safetensors'))
                del value,gradient
            numeric={label:torch.equal(actual['control'][label].view(torch.uint8),actual['candidate'][label].view(torch.uint8)) for label in actual['control']}
            require(all(numeric.values()),'Representation-only layout changed native operation bytes')
            del actual,x,incoming
            group_record['numerical'].append({'tokens':tokens,'native_output_byte_exact':numeric['output'],'native_input_VJP_byte_exact':numeric['input_vjp'],
                'input_geometry':'Actual MLP1024chunk / full-row frozen QKV base projection; checkpoint weights actual, input/upstream synthetic BF16','seed':1903+group_index*100+tokens})
        for tokens in (1024,2047):
            x,incoming=inputs_for(tokens)
            per_state={}
            for host_state in ('cold','warm'):
                block=[]
                for position,arm in enumerate(('control','candidate','candidate','control')):
                    native=natives[arm]
                    if host_state=='cold':native.clear_native_marlin_caches()
                    else:native.clear_native_marlin_gpu_cache()
                    torch.cuda.synchronize();before=cache_state(native,handlers[arm]);wall=time.perf_counter()
                    value,gradient=operation(arm,x,incoming);torch.cuda.synchronize()
                    elapsed=time.perf_counter()-wall;after=cache_state(native,handlers[arm]);del value,gradient
                    row={'group':group,'tokens':tokens,'host_state':host_state,'ABBA_position':position,'arm':arm,'complete_seconds':elapsed,
                        'native_counter_delta':counter_delta(before['native'],after['native']),
                        'rowmajor_counter_delta':counter_delta(before['rowmajor'],after['rowmajor']) if before['rowmajor'] else None}
                    expected=len(unique_specs(meta))
                    require(row['native_counter_delta']['native_repack_calls']==expected,'Both-arm GPU prepared cache miss count differs')
                    if arm=='control':
                        key='CPU_input_layout_misses' if host_state=='cold' else 'CPU_input_layout_hits'
                        require(row['native_counter_delta'][key]==expected,'Control cold/warm host cache state differs')
                    else:
                        key='host_rowmajor_misses' if host_state=='cold' else 'host_rowmajor_hits'
                        require(row['rowmajor_counter_delta'][key]==expected,'Candidate cold/warm row cache state differs')
                    block.append(row);timings.append(row)
                ca=statistics.median(r['complete_seconds'] for r in block if r['arm']=='control')
                cb=statistics.median(r['complete_seconds'] for r in block if r['arm']=='candidate')
                decision={'tokens':tokens,'host_state':host_state,'control_seconds':ca,'candidate_seconds':cb,'time_ratio':cb/ca}
                group_record['ABBA_blocks'].append(decision);per_state[host_state]=decision
            weights=plan['timing']['host_state_weights']
            pa=sum(weights[state]*per_state[state]['control_seconds'] for state in per_state)/sum(weights.values())
            pb=sum(weights[state]*per_state[state]['candidate_seconds'] for state in per_state)/sum(weights.values())
            proxy={'tokens':tokens,'control_weighted_proxy_seconds':pa,'candidate_weighted_proxy_seconds':pb,
                'weighted_proxy_time_ratio':pb/pa,'warm_time_ratio':per_state['warm']['time_ratio'],
                'stop_clearly_slower_proxy':pb/pa>=plan['timing']['stop_proxy_time_ratio'],
                'stop_severe_warm_regression':per_state['warm']['time_ratio']>=plan['timing']['stop_warm_time_ratio'],
                'scope':'472miss/358hit projection-level host-cache mix approximation; no fulltraining estimate'}
            group_record.setdefault('weighted_proxies',[]).append(proxy)
            del x,incoming
            if proxy['stop_clearly_slower_proxy'] or proxy['stop_severe_warm_regression']:
                early_stop=True;break
        group_record['cache']={arm:cache_state(natives[arm],handlers[arm]) for arm in natives}
        records.append(group_record)
        for native in natives.values():native.clear_native_marlin_caches()
        group_record['cache_after_clear']={arm:cache_state(natives[arm],handlers[arm]) for arm in natives}
        require(all(state['native']['GPU_projection_entries']==state['native']['CPU_input_layout_bytes']==state['native']['CPU_prepared_bytes']==0
            and (state['rowmajor'] is None or state['rowmajor']['host_rowmajor_bytes']==0)
            for state in group_record['cache_after_clear'].values()),'Group cache release failed')
        if early_stop:break
        del modules,a,b,handler,natives,handlers
        torch.cuda.empty_cache()
    torch.cuda.synchronize();stop.set();guardian.join();nvml.nvmlShutdown()
    report={'schema':'sft31_gpu_input_layout_operation_v1','status':'actual_operation_screen_complete','records':records,'timings':timings,
        'early_stopped_not_faster':early_stop,'peak_host_RSS_bytes':peaks['RSS'],'peak_NVML_total_bytes':peaks['NVML_total'],
        'NVML_baseline_bytes':baseline,'peak_Torch_allocated_bytes':torch.cuda.max_memory_allocated(),'parent_work_seconds':time.monotonic()-began,
        'source_sha256':plan['source_sha256'],'retained_arrays_sha256':{str(p):sha(p) for p in args.output.glob('*.safetensors')},
        'scope':'Actual checkpoint/native-linear/chunked-MLP operation only; cold host-layout fill and warm host-cache reuse separate. No fulltraining gain or quality promotion.',
        'whole_training_speedup':None,'training_quality':'unmeasured'}
    with (args.output/'gpu-input-layout-operation.json').open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'records':len(records),'early_stopped_not_faster':early_stop,'parent_work_seconds':report['parent_work_seconds']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
