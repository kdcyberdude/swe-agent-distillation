"""Compile original/reordered Marlin and compare full native bytes on SM89."""
import argparse
import gc
import os
from pathlib import Path
import signal
import sys
import time

try:
    from . import large_sft_marlin_mn_swizzle as candidate
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_marlin_mn_swizzle as candidate
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[2]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('210second Marlin swizzle screen')))
    signal.alarm(210)
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import qat_actor_native_marlin_linear_v4 as native
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[2].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    native.disable_native_marlin_cpu_mirror()
    output.mkdir(parents=True,exist_ok=False)
    began = time.monotonic()
    report = dict(schema='large_sft_marlin_MN_swizzle_screen_v1',physical_gpu=2,runtime_uuid=str(props.uuid),
        source_sha256=plan['source_sha256'],cases=[],complete=False,policy=metrics.POLICY,
        MFU_qualified=False,training_quality_qualified=False,
        scope='Actual layer58/59QATweights, retained normalizedattentioninputs are explicitly MLP-inputproxy; dense seeded input control. Only1024/43008/5376 no-split-KGUP, same original128blocks/256threads/101376sharedbytes. No model admission.')
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    publish()
    backend = candidate.bind(torch,plan['Marlin_upstream_directory'],plan['Marlin_swizzle_build_directory'])
    build = Path(plan['Marlin_swizzle_build_directory'])
    report.update(binary=dict(path=backend.__file__,sha256=base.sha(backend.__file__)),
        compiled_sources={str(p):base.sha(p) for p in build.iterdir() if p.suffix in ('.cu','.cpp','.h')},
        original_hardware=backend.original_evidence(0),candidate_hardware=backend.swizzled_evidence(0))
    publish()
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    retained = load_file(plan['capture']['path'])['inputs'][:,:1024].cuda().contiguous()
    generator = torch.Generator().manual_seed(37)
    synthetic = torch.randn((1,1024,5376),generator=generator,dtype=torch.bfloat16).cuda()
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','swizzled_Marlin_decode')
    for layer in (58,59):
        stems = tuple(f'model.language_model.layers.{layer}.mlp.{name}_proj' for name in ('gate','up'))
        with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
            packed = torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in stems]).cuda()
            scales = torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in stems]).cuda()
        weight = decode.decode_weight(packed,scales)
        descriptor = native.make_native_marlin_spec(native.BASE,stems[0],(43008,5376))
        descriptor.update(group_stems=stems,group_shape=(43008,5376),output_slice=(0,43008))
        q,permuted_scales = native._native_prepared(descriptor,retained.device)
        workspace = marlin.marlin_make_workspace_new(retained.device)
        for kind,inputs in [('retained_normalized_attention_proxy',retained),('dense_seeded',synthetic)]:
            flat = inputs[0]
            def call(function):
                result = torch.empty((1024,43008),device=inputs.device,dtype=torch.bfloat16)
                return function(flat,q,permuted_scales,workspace,result).reshape(1,1024,43008)
            native_output = native._native_forward(inputs,descriptor)
            reference,actual = call(backend.reference),call(backend.forward)
            bits = [torch.equal(value.view(torch.int16),native_output.view(torch.int16)) for value in (reference,actual)]
            row = dict(layer=layer,inputs=kind,compiled_original_and_swizzled_bytes_equal_native=bits,
                differing_BF16_elements=[int((value.view(torch.int16)!=native_output.view(torch.int16)).sum()) for value in (reference,actual)],
                accuracy_chunks=[],passed=False)
            report['cases'].append(row);publish()
            assert all(bits),'Compiled original or reordered full native BF16 bytes differ'
            dense = weight.double().T
            for start in range(0,1024,128):
                expected = inputs[:,start:start+128].double()@dense
                checks = {name:metrics.metric(torch,value[:,start:start+128],expected)
                    for name,value in [('native',native_output),('swizzled',actual)]}
                passed = all(x['finite'] and x['relative_L2']<=.005 and x['max_representation_excess_over_RMS']<=.02 and x['significant_outlier_count']==0 for x in checks.values())
                row['accuracy_chunks'].append(dict(start=start,comparisons=checks,passed=passed))
                if not passed:publish()
                assert passed,'Fixed full-coordinate represented-input FP64 gate failed'
                del expected
            del dense,native_output,reference,actual
            baseline = timing.timed(torch,lambda:native._native_forward(inputs,descriptor))
            recompiled = timing.timed(torch,lambda:call(backend.reference))
            proposed = timing.timed(torch,lambda:call(backend.forward))
            row.update(passed=True,timing=dict(native=baseline,recompiled_original=recompiled,swizzled=proposed),
                speedup_vs_native=baseline['median_seconds']/proposed['median_seconds'],
                speedup_vs_recompiled_original=recompiled['median_seconds']/proposed['median_seconds'])
            publish()
        del weight,packed,scales,q,permuted_scales,workspace
        native.clear_native_marlin_gpu_cache();gc.collect();torch.cuda.empty_cache()
    report.update(complete=True,passed=True);publish();signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
