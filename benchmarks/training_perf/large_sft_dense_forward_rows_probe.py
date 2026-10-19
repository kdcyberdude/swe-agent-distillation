"""Screen larger BF16 dense forward groups against original1024 Marlin work.

Seeded inputs are geometry proxies. Timing excludes decode for both variants;
the native baseline produces/discards each1024 output without a stacking copy.
Only a >1.10x candidate proceeds to all-coordinate same-input FP64 checks.
"""
import argparse
import gc
import os
from pathlib import Path
import signal
import sys
import time

try:
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_dense_linear_probe as parent

base = parent.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second dense rows bound')))
    signal.alarm(180)
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    from safetensors import safe_open
    import qat_actor_native_marlin_linear_v4 as native
    import large_sft_rmsnorm_oracle as metrics
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','dense_rows_decode')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    native.disable_native_marlin_cpu_mirror()
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_dense_forward_rows_screen_v1',physical_gpu=card,
        source_sha256=plan['source_sha256'],runtime_uuid=str(props.uuid),cases=[],complete=False,
        policy=metrics.POLICY,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    began = time.monotonic()
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    for layer in (58,59):
        for kind in ('gate_up','down'):
            stems = tuple(f'model.language_model.layers.{layer}.mlp.'+name for name in (
                ('gate_proj','up_proj') if kind == 'gate_up' else ('down_proj',)))
            with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
                packed = torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in stems]).cuda()
                scales = torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in stems]).cuda()
            weight = decode.decode_weight(packed,scales)
            width,inner = weight.shape
            descriptor = native.make_native_marlin_spec(native.BASE,stems[0],(width,inner))
            descriptor.update(group_stems=stems,group_shape=(width,inner),output_slice=(0,width))
            for rows in (2048,4096,8192):
                generator = torch.Generator().manual_seed(7+layer+rows)
                inputs = torch.randn((1,rows,inner),generator=generator,dtype=torch.bfloat16).cuda()
                def control():
                    for part in inputs.split(1024,dim=1):
                        result = native._native_forward(part,descriptor)
                        del result
                def candidate():return torch.nn.functional.linear(inputs,weight)
                baseline = parent.timed(torch,control);proposed = parent.timed(torch,candidate)
                speedup = baseline['median_seconds']/proposed['median_seconds']
                item = dict(layer=layer,kind=kind,rows=rows,shape=[rows,width,inner],
                    timing=dict(native1024=baseline,dense=proposed),speedup=speedup,
                    actual_model_inputs=False,accuracy_chunks=[],accuracy_required=speedup>1.10)
                report['cases'].append(item);publish()
                if speedup>1.10:
                    original = torch.cat([native._native_forward(part,descriptor) for part in inputs.split(1024,dim=1)],dim=1)
                    actual = candidate()
                    item['all_BF16_bytes_equal_native'] = torch.equal(original.view(torch.int16),actual.view(torch.int16))
                    item['differing_BF16_elements'] = int((original.view(torch.int16)!=actual.view(torch.int16)).sum())
                    reference_weight = weight.double().T
                    for first in range(0,rows,128):
                        expected = inputs[:,first:first+128].double()@reference_weight
                        checks = {name:metrics.metric(torch,value[:,first:first+128],expected)
                            for name,value in [('native',original),('dense',actual)]}
                        passed = all(x['finite'] and x['relative_L2']<=.005 and x['max_representation_excess_over_RMS']<=.02 and x['significant_outlier_count']==0 for x in checks.values())
                        item['accuracy_chunks'].append(dict(first=first,comparisons=checks,passed=passed))
                        if not passed:publish()
                        assert passed,'Fixed complete-coordinate dense forward FP64 gate failed'
                        del expected
                    del original,actual,reference_weight
                del inputs
                publish()
            del packed,scales,weight
            native.clear_native_marlin_gpu_cache();gc.collect();torch.cuda.empty_cache()
    report.update(complete=True,decision='Synthetic geometry/operation screen only. Model integration needs actual MLP operands, full nonlinear/gradient gates and bounded unchanged trajectory tests; no model claim.')
    publish();signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
