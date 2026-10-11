"""Default-off same-input native norm forward/input-VJP byte comparison at32K."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    assert plan['schema'] == 'root_native_norm_retirement32K_v1' and plan['admitted'] is True
    assert plan['worker_sha256'] == sha(__file__) and not output.exists()
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == plan['gpu_uuid'] and len(os.sched_getaffinity(0)) == 1
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('150s norm comparison')))
    signal.alarm(150)
    began = time.monotonic()
    sys.path[:0] = [str(ROOT/'grpo_workstation_lab/adapters'), str(ROOT/'benchmarks')]
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == plan['gpu_uuid'].removeprefix('GPU-')
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(14*2**30 / torch.cuda.get_device_properties(0).total_memory)
    import qat_actor_eager_native_norm_forward_v2 as original
    p = HERE/'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py'
    spec = importlib.util.spec_from_file_location('norm_retirement', p)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    candidate = module.create(torch, original, enabled=True)
    cases = []
    for suffix, weighted in [((5376,),True),((32,512),True),((32,256),True),((4,512),True),((16,256),True),((4,512),False),((16,256),False)]:
        generator = torch.Generator(device='cuda').manual_seed(32768+sum(suffix)+weighted)
        shape = (1,32768,*suffix)
        inputs = torch.randn(shape,dtype=torch.bfloat16,device='cuda',generator=generator).mul_(.03125).requires_grad_()
        incoming = torch.randn(shape,dtype=torch.bfloat16,device='cuda',generator=generator).mul_(.03125)
        weight = torch.randn((suffix[-1],),dtype=torch.bfloat16,device='cuda',generator=generator).mul_(.03125).add_(1) if weighted else None
        norm = SimpleNamespace(with_scale=weighted,weight=weight,eps=1e-6,_actor_eager_norm_stem='retained_native32K_shape')
        y = original.chunked_forward(norm,inputs)
        control_dx, = torch.autograd.grad(y,inputs,incoming)
        control_y = y.detach();del y
        y = candidate(norm,inputs)
        candidate_dx, = torch.autograd.grad(y,inputs,incoming)
        for name,a,b in [('forward',control_y,y.detach()),('input_VJP',control_dx,candidate_dx)]:
            assert a.shape == b.shape == inputs.shape and a.dtype == b.dtype == torch.bfloat16
            for start in range(0,32768,1024):
                x,z=a[:,start:start+1024].contiguous(),b[:,start:start+1024].contiguous()
                assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(z).all())
                assert torch.equal(x.view(torch.uint16),z.view(torch.uint16)),(suffix,weighted,name,start)
        cases.append(dict(shape=list(shape),weighted=weighted,tokens=32768,forward_and_input_VJP_byte_exact=True,
            compared_elements=2*inputs.numel(),original_same1024_native_chunks=True,frozen_scale=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del inputs,incoming,weight,norm,y,control_y,control_dx,candidate_dx,a,b,x,z
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    signal.alarm(0)
    result=dict(schema='root_native_norm_retirement32K_result_v1',passed=True,cases=cases,
        worker_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256=plan['source_sha256'],new_arithmetic=False,fullmodel_qualified=False,fullcycle_qualified=False,
        quality_qualified=False,MFU=None,scope='Same original native forward chunks and previous local VJP with frozen norm scales. Absolute derivative and policy quality unchanged.')
    output.mkdir()
    with (output/'result.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run:
        assert args.plan and args.output
        run(args.plan,args.output)
    else:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
