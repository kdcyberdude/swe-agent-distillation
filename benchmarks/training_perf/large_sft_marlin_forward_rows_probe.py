"""Screen larger native gate/up forward row batches; no training integration.

Use actual normalized attention inputs as an explicitly labelled MLP-input
proxy. Compare every returned BF16 bit with original1024-row native calls.
Backward geometry is outside this probe and cannot be changed on its evidence.
"""
import argparse
import os
from pathlib import Path
import signal
import statistics
import sys
import time

try:
    from . import large_sft_run as base
    from . import large_sft_dense_linear_probe as shared
except ImportError:
    import large_sft_run as base
    import large_sft_dense_linear_probe as shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    assert plan['policy'] == shared.POLICY
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    gpu = plan['physical_gpu']
    assert gpu in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[gpu]
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('150second Marlin screen')))
    signal.alarm(150)
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import qat_actor_native_marlin_linear_v4 as native
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    native.disable_native_marlin_cpu_mirror()
    values = load_file(plan['capture']['path'])
    inputs = values['inputs'].cuda()
    del values
    layer = 59
    stems = tuple(f'model.language_model.layers.{layer}.mlp.{name}_proj' for name in ['gate','up'])
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        packed = torch.cat([reader.get_tensor(s+'.weight_packed') for s in stems]).cuda()
        scales = torch.cat([reader.get_tensor(s+'.weight_scale') for s in stems]).cuda()
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','rows_probe_decode')
    weight = decode.decode_weight(packed,scales)
    n,k = weight.shape
    descriptor = native.make_native_marlin_spec(native.BASE,stems[0],(n,k))
    descriptor.update(group_stems=stems,group_shape=(n,k),output_slice=(0,n))
    original_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    began = time.monotonic()
    report = dict(schema='large_sft_marlin_forward_rows_v1',physical_gpu=gpu,
        source_sha256=plan['source_sha256'],capture=plan['capture'],input_is_actual_MLP_activation=False,
        scope=__doc__,policy=plan['policy'],cases=[],MFU_qualified=False,training_quality_qualified=False)
    def operation(rows):
        pieces = [native._native_forward(x,descriptor) for x in inputs.split(rows,dim=-2)]
        return torch.cat(pieces,dim=-2)
    try:
        expected = operation(1024)
        selected = [0,1,127,128,1023,2047,16105,32211]
        reference = inputs[:,selected].double()@weight.double().T
        check = metrics.metric(torch,expected[:,selected],reference)
        report['native_FP64'] = check
        assert check['finite'] and check['relative_L2'] <= .005
        assert check['max_representation_excess_over_RMS'] <= .02 and check['significant_outlier_count'] == 0
        del reference,weight,packed,scales
        for rows in [2048,4096,8192]:
            equal = True
            for start in range(0,inputs.shape[-2],rows):
                actual = native._native_forward(inputs[:,start:start+rows],descriptor)
                equal &= bool(torch.equal(actual.view(torch.int16),expected[:,start:start+rows].view(torch.int16)))
                del actual
            report['cases'].append(dict(forward_rows=rows,every_BF16_output_bit_equal=equal))
        del expected
        for rows in [1024,2048,4096,8192]:
            result = operation(rows)
            del result
            torch.cuda.synchronize()
            samples = []
            for _ in range(3):
                start,stop = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                result = operation(rows)
                stop.record()
                stop.synchronize()
                samples.append(start.elapsed_time(stop)/1000)
                del result
            report.setdefault('timings',{})[str(rows)] = dict(samples=samples,median_seconds=statistics.median(samples))
        report.update(passed=all(x['every_BF16_output_bit_equal'] for x in report['cases']),
            seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(args.output/'result.json',report)
    finally:torch.utils.deterministic.fill_uninitialized_memory = original_fill
    signal.alarm(0)


if __name__ == '__main__':main()
