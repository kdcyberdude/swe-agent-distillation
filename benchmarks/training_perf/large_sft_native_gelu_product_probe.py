"""Native GELU/multiply full-byte and represented-stage FP64 operation gates."""
import argparse
import math
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_native_gelu_product as candidate
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_native_gelu_product as candidate
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second native GELU screen')))
    signal.alarm(300);began = time.monotonic()
    import torch
    from safetensors import safe_open
    from torch.utils.checkpoint import checkpoint
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(10*2**30/props.total_memory)
    backend = candidate.bind(torch,plan['native_gelu_source'],plan['license'],plan['build_directory'])
    fused = candidate.create(torch,backend)
    def native_forward(g,u,debug):return torch.nn.functional.gelu(g,approximate='tanh')*u,None
    def native_backward(g,u,h,debug):return torch.ops.aten.gelu_backward(h*u,g,approximate='tanh'),h*torch.nn.functional.gelu(g,approximate='tanh')
    custom_native = candidate.create(torch,SimpleNamespace(forward=native_forward,backward=native_backward))
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_native_gelu_product_operation_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],cases=[],complete=False,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
        policy=metrics.POLICY,actual_MLP_input=False,scope=__doc__,
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def equal(a,b):return torch.equal(a.view(torch.int16),b.view(torch.int16))
    for record in plan['captures']:
        assert base.sha(record['path']) == record['sha256']
        with safe_open(record['path'],framework='pt',device='cpu') as reader:
            values = [reader.get_tensor(name).reshape(1,1024,21504).cuda().repeat(1,2,1)
                for name in ('gate','up','g_hidden')]
        combined = torch.cat(values[:2],dim=-1)
        gate,up = combined[:,:,:21504].detach().requires_grad_(),combined[:,:,21504:].detach().requires_grad_()
        incoming = values[2];del values
        version = [v._version for v in (gate,up,incoming)]
        activation = torch.nn.functional.gelu(gate,approximate='tanh')
        original = activation*up
        expected = torch.autograd.grad(original,(gate,up),incoming)
        with torch.no_grad():
            value,debug_activation = backend.forward(gate,up,True)
            gg,gu,debug_ga = backend.backward(gate,up,incoming,True)
            native_ga = incoming*up
            bits = [equal(a,b) for a,b in zip((value,debug_activation,gg,gu,debug_ga),
                (original,activation,*expected,native_ga))]
        row = dict(layer=record['layer'],incoming=record['incoming'],all_full_native_Y_activation_GG_GU_GA_bytes=bits,
            gate_stride=list(gate.stride()),up_stride=list(up.stride()),comparisons_FP64={},passed=False)
        report['cases'].append(row);publish()
        assert all(bits),'Native scalar GELU/multiply bytes differ'
        with torch.no_grad():
            zero = torch.zeros_like(incoming)
            zg,zu,za = backend.backward(gate,up,zero,True)
            row['zero_incoming_native_bytes'] = [equal(zg,torch.ops.aten.gelu_backward(zero*up,gate,approximate='tanh')),
                equal(zu,zero*activation),equal(za,zero*up)]
            assert all(row['zero_incoming_native_bytes']) and not zg.count_nonzero() and not zu.count_nonzero()
            del zero,zg,zu,za
            x = gate.double()
            beta = math.sqrt(2/math.pi)
            t = (beta*(x+.044715*x*x*x)).tanh()
            references = [('activation',debug_activation,lambda:.5*x*(1+t)),
                ('multiply',value,lambda:activation.double()*up.double()),
                ('GELU_VJP',gg,lambda:native_ga.double()*(.5*(1+t)+.5*x*(1-t*t)*beta*(1+3*.044715*x*x))),
                ('multiply_VJP',gu,lambda:activation.double()*incoming.double())]
            for name,actual,reference in references:
                check = metrics.metric(torch,actual,reference())
                row['comparisons_FP64'][name] = check
                publish()
                assert check['finite'] and check['relative_L2']<=.005 and check['max_representation_excess_over_RMS']<=.02 and check['significant_outlier_count']==0,'Fixed same-represented-stage FP64 gate failed'
            del references,x,t
        del value,debug_activation,gg,gu,debug_ga,native_ga,original,expected,activation,actual
        def stage(arm):
            if arm == 'checkpoint_native':
                result = checkpoint(lambda g,u:torch.nn.functional.gelu(g,approximate='tanh')*u,
                    gate,up,use_reentrant=False,preserve_rng_state=False)
            else:result = (custom_native if arm == 'custom_native' else fused)(gate,up)
            gradients = torch.autograd.grad(result,(gate,up),incoming)
            return result,gradients
        times = {arm:timing.timed(torch,lambda arm=arm:stage(arm))
            for arm in ('checkpoint_native','custom_native','fused')}
        row.update(passed=True,timing=times,
            fused_speedup=times['checkpoint_native']['median_seconds']/times['fused']['median_seconds'],
            custom_native_speedup=times['checkpoint_native']['median_seconds']/times['custom_native']['median_seconds'],
            operands_unmutated=version == [v._version for v in (gate,up,incoming)])
        assert row['operands_unmutated']
        publish();del gate,up,incoming,combined
    assert len(report['cases']) == 4
    report.update(complete=True,passed=all(r['passed'] for r in report['cases']))
    publish();signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
