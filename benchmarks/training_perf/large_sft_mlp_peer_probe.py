"""Cross-SM native frozen MLP byte/FP64 gate before whole-tile work sharing.

Use retained normalized attention inputs as an explicitly labeled MLP-input
proxy, and retained actual down-projection incoming rows plus a dense control.
The original grouped gate/up reuse and per-projection native VJPs are retained.
"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

try:
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_dense_linear_probe as parent

base = parent.base


def member(plan,output,card):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120second peer-MLP member')))
    signal.alarm(120)
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    import qat_actor_native_marlin_linear_v4 as native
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
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','peer_MLP_decode')
    reuse = base.load(base.RESEARCH/
        'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','peer_MLP_original_reuse')
    config = base.read(native.BASE/'config.json')['text_config']
    assert config['hidden_activation'] == 'gelu_pytorch_tanh'
    inputs = load_file(plan['capture']['path'])['inputs'][:,:1024].cuda().contiguous()
    assert tuple(inputs.shape) == (1,1024,5376)
    output.mkdir(parents=True,exist_ok=True)
    began = time.monotonic()
    report = dict(physical_gpu=card,runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],
        actual_MLP_input=False,scope=__doc__,cases=[],complete=False,MFU_qualified=False)
    def publish():
        report.update(passed=bool(report['cases']) and all(c['passed'] for c in report['cases']),
            complete=len(report['cases']) == 4,seconds=time.monotonic()-began,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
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
        assert retained.ndim == 2 and retained.shape[-1] == 5376
        actual_go = retained.repeat((1024+len(retained)-1)//len(retained),1)[:1024].unsqueeze(0).contiguous()
        generator = torch.Generator(device='cpu').manual_seed(7)
        dense_go = (torch.randn(tuple(actual_go.shape),generator=generator,
            dtype=torch.bfloat16)*.001).cuda()
        for name,incoming in (('actual_rows_proxy',actual_go),('dense',dense_go)):
            x = inputs.detach().requires_grad_()
            with reuse.sibling_output_reuse(native,True) as (reuse_stats,begin,end):
                begin(dict(path=specs['gate']['path'],stems=list(grouped)),x)
                gate = native.NativeMarlinFixedBase.apply(x,weights['gate'],specs['gate'])
                activated = torch.nn.functional.gelu(gate,approximate='tanh')
                up = native.NativeMarlinFixedBase.apply(x,weights['up'],specs['up'])
                hidden = activated*up
                end()
                y = native.NativeMarlinFixedBase.apply(hidden,weights['down'],specs['down'])
                gradients = {}
                def hook(key):
                    def capture_gradient(value):gradients[key] = value.detach()
                    return capture_gradient
                gate.register_hook(hook('gate'))
                up.register_hook(hook('up'))
                hidden.register_hook(hook('hidden'))
                dx, = torch.autograd.grad(y,x,incoming)
            tensors = {k:v.detach().contiguous() for k,v in dict(gate=gate,up=up,
                activated=activated,hidden=hidden,Y=y,gX=dx,**{'g_'+k:v for k,v in gradients.items()}).items()}
            reference_path = output/f'layer{layer}.{name}.gpu2.safetensors'
            same = {}
            if card == 2:save_file({k:v.cpu() for k,v in tensors.items()},str(reference_path))
            else:
                original = load_file(reference_path)
                same = {k:torch.equal(v.view(torch.int16).cpu(),original[k].view(torch.int16)) for k,v in tensors.items()}
            checks = {}
            with torch.no_grad():
                for kind,value,operand in (('gate',gate,x),('up',up,x),('down',y,hidden)):
                    reference = operand.double()@weights[kind].double().T
                    checks['forward_'+kind] = metrics.metric(torch,value,reference)
                    del reference
                branch = {}
                for kind,go in (('gate',gradients['gate']),('up',gradients['up']),('down',incoming)):
                    actual = go@weights[kind]
                    reference = go.double()@weights[kind].double()
                    checks['VJP_'+kind] = metrics.metric(torch,actual,reference)
                    del reference
                    if kind == 'down':assert torch.equal(actual,gradients['hidden'])
                    else:branch[kind] = actual
                assert torch.equal(dx,branch['gate']+branch['up'])
            passed = all(same.values()) and all(c['finite'] and c['relative_L2'] <= .005
                and c['max_representation_excess_over_RMS'] <= .02 and c['significant_outlier_count'] == 0
                for c in checks.values())
            report['cases'].append(dict(layer=layer,incoming=name,all_tensor_bytes_equal_gpu2=same,
                comparisons=checks,reuse=reuse_stats,passed=passed))
            publish()
            assert passed,'Cross-SM MLP byte or fixed FP64 primitive gate failed'
            del x,gate,activated,up,hidden,y,dx,tensors,gradients,checks,branch,actual
        del weights,specs,retained,actual_go,dense_go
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
                '--member',str(card)],check=True,timeout=130)
        rows = [base.read(args.output/f'gpu{card}.result.json') for card in (2,5)]
        base.write(args.output/'result.json',dict(schema='large_sft_cross_SM_MLP_screen_v1',
            ranks=rows,source_sha256=plan['source_sha256'],passed=all(r['passed'] and r['complete'] for r in rows),
            actual_MLP_input=False,MFU_qualified=False,training_quality_qualified=False))
