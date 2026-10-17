"""Paired MLP operation: original physical1024 forward, native2048 backward.

Normalized attention inputs and repeated captured down incoming remain proxies.
Check complete Y/gX bytes and all six represented-input FP64 primitives before
model admission. Every Marlin forward uses its original1024 row geometry.
"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

try:
    from . import large_sft_mlp_peer_probe as parent
    from . import large_sft_paired_mlp as paired
except ImportError:
    import large_sft_mlp_peer_probe as parent
    import large_sft_paired_mlp as paired

base = parent.base


def member(plan,output,card):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('130second pairedMLP member')))
    signal.alarm(130)
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import qat_actor_native_marlin_linear_v4 as native
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    native.disable_native_marlin_cpu_mirror()
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','paired_MLP_decode')
    reuse = base.load(base.RESEARCH/
        'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','paired_MLP_control_reuse')
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    inputs = load_file(plan['capture']['path'])['inputs'][:,:2048].cuda().contiguous()
    output.mkdir(parents=True,exist_ok=True)
    began = time.monotonic()
    report = dict(physical_gpu=card,runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],
        actual_MLP_input=False,scope=__doc__,cases=[],complete=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(complete=len(report['cases'])==4,passed=bool(report['cases']) and all(c['passed'] for c in report['cases']),
            seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/f'gpu{card}.result.json',report)
    for layer in (58,59):
        stems = {kind:f'model.language_model.layers.{layer}.mlp.{kind}_proj' for kind in ('gate','up','down')}
        weights,specs = {},{}
        for kind,stem in stems.items():
            with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
                packed = reader.get_tensor(stem+'.weight_packed').cuda()
                scales = reader.get_tensor(stem+'.weight_scale').cuda()
            weights[kind] = decode.decode_weight(packed,scales)
            specs[kind] = native.make_native_marlin_spec(native.BASE,stem,tuple(weights[kind].shape))
            del packed,scales
        grouped = tuple(stems[k] for k in ('gate','up'))
        for kind,bounds in (('gate',(0,21504)),('up',(21504,43008))):
            specs[kind].update(group_stems=grouped,group_shape=(43008,5376),output_slice=bounds)
        capture = base.read(plan['incoming_captures'][str(layer)])
        assert base.sha(capture['path']) == capture['sha256']
        retained = load_file(capture['path'])['incoming'].cuda()
        actual_go = retained.repeat((2048+len(retained)-1)//len(retained),1)[:2048].unsqueeze(0).contiguous()
        generator = torch.Generator(device='cpu').manual_seed(31)
        dense_go = (torch.randn(actual_go.shape,generator=generator,dtype=torch.bfloat16)*.001).cuda()
        collecting = [False]
        values,gradients = {},{}
        class Projection:
            def __init__(self,kind):self.kind=kind;self._actor_native_marlin_spec=specs[kind]
            def __call__(self,x):
                y = native.NativeMarlinFixedBase.apply(x,weights[self.kind],specs[self.kind])
                if collecting[0] and torch.is_grad_enabled():
                    values[self.kind] = x.detach(),y.detach()
                    def hook(incoming,kind=self.kind):gradients[kind] = incoming.detach()
                    y.register_hook(hook)
                return y
        module = SimpleNamespace(**{kind+'_proj':Projection(kind) for kind in ('gate','up','down')},
            act_fn=lambda x:torch.nn.functional.gelu(x,approximate='tanh'))
        for name,go in (('actual_rows_proxy',actual_go),('dense',dense_go)):
            x = inputs.detach().requires_grad_()
            with reuse.sibling_output_reuse(native,True) as (_,begin,end):
                def original(value):
                    outputs = []
                    for part in value.split(1024,dim=-2):
                        begin(dict(path=specs['gate']['path'],stems=list(grouped)),part)
                        hidden = module.act_fn(module.gate_proj(part))*module.up_proj(part)
                        end()
                        outputs.append(module.down_proj(hidden))
                    return torch.cat(outputs,dim=-2)
                reference = original(x)
                reference_gx, = torch.autograd.grad(reference,x,go)
                stats = dict(warm_forward_calls_checked=0,warm_forward_elements_checked=0,paired_forward_calls=0)
                collecting[0] = True
                with paired.reuse_helper()(native,True) as (_,pair_begin,pair_end),paired.physical_forward(torch,marlin) as physical:
                    y = paired.forward(torch,module,x,original,pair_begin,pair_end,stats,True)
                    gx, = torch.autograd.grad(y,x,go)
                collecting[0] = False
            bits = [torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in ((y,reference),(gx,reference_gx))]
            checks = {}
            for kind,(operand,value) in values.items():
                checks['forward_'+kind] = metrics.metric(torch,value,operand.double()@weights[kind].double().T)
                actual = gradients[kind].reshape(-1,weights[kind].shape[0])@weights[kind]
                expected = gradients[kind].reshape(-1,weights[kind].shape[0]).double()@weights[kind].double()
                checks['VJP_'+kind] = metrics.metric(torch,actual,expected)
            passed = all(bits) and len(checks)==6 and physical['paired_logical_calls']==2 and physical['original1024_physical_calls']==4
            passed = passed and all(c['finite'] and c['relative_L2']<=.005 and c['max_representation_excess_over_RMS']<=.02 and c['significant_outlier_count']==0 for c in checks.values())
            report['cases'].append(dict(layer=layer,incoming=name,all_Y_gX_bytes_equal_1024=bits,
                comparisons_FP64=checks,physical_forward=physical,forward_checks=stats,passed=passed))
            publish()
            assert passed,'Paired native MLP forward/VJP byte or fixed FP64 gate failed'
            del x,y,gx,reference,reference_gx,actual,expected
            values.clear();gradients.clear()
        del weights,specs,retained,actual_go,dense_go,module
        native.clear_native_marlin_gpu_cache()
        torch.cuda.empty_cache()
    signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--member',type=int,choices=(2,5))
    args = parser.parse_args()
    plan = base.read(args.plan)
    if args.member is not None:member(plan,args.output,args.member)
    else:
        for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
        for card in (2,5):
            subprocess.run([sys.executable,__file__,'--plan',str(args.plan),'--output',str(args.output),
                '--member',str(card)],check=True,timeout=140)
        ranks = [base.read(args.output/f'gpu{card}.result.json') for card in (2,5)]
        base.write(args.output/'result.json',dict(schema='large_sft_paired_MLP_operation_v1',ranks=ranks,
            source_sha256=plan['source_sha256'],passed=all(r['passed'] and r['complete'] for r in ranks),
            complete=True,MFU_qualified=False,training_quality_qualified=False))
