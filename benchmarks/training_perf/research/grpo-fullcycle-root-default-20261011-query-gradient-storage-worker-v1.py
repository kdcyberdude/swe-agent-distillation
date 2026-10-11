"""Default-off byte-exact full32K local/global VJP storage comparison."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    assert plan['schema'] == 'root_query_BF16_storage32K_v1' and plan['admitted'] is True
    assert plan['worker_sha256'] == sha(__file__) and not output.exists()
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == plan['gpu_uuid'] and len(os.sched_getaffinity(0)) == 1
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('150s VJP comparison')))
    signal.alarm(150)
    began = time.monotonic()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == plan['gpu_uuid'].removeprefix('GPU-')
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(14*2**30 / torch.cuda.get_device_properties(0).total_memory)
    old = load(HERE / 'sft31-32k-context-resume-20261011-attention-candidate-v1.py', 'original_core').create(torch, enabled=True)
    new = load(HERE / 'grpo-fullcycle-root-default-20261011-query-gradient-storage-v1.py', 'storage_core').create(torch, enabled=True)
    cases = []
    for window, dim, kv in [(1024, 256, 16), (None, 512, 4)]:
        generator = torch.Generator(device='cuda').manual_seed(32768+dim)
        def operand(heads):
            return torch.randn((1, 32768, heads, dim), dtype=torch.bfloat16, device='cuda', generator=generator).mul_(.03125).transpose(1, 2)
        q, k, v = operand(32), operand(kv), operand(kv)
        incoming = torch.randn((1, 32768, 32, dim), dtype=torch.bfloat16, device='cuda', generator=generator).mul_(.03125)
        with torch.no_grad():
            control = old.vjp(q, k, v, incoming, window)
            candidate = new.vjp(q, k, v, incoming, window)
            elements = {}
            for name, a, b in zip(('gQ', 'gK', 'gV'), control, candidate):
                assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
                checked = 0
                for head in range(a.shape[1]):
                    for start in range(0, 32768, 1024):
                        x, y = a[:, head, start:start+1024].contiguous(), b[:, head, start:start+1024].contiguous()
                        assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
                        assert torch.equal(x.view(torch.uint16), y.view(torch.uint16)), (name, head, start)
                        checked += x.numel()
                elements[name] = checked
            assert old.ledger == new.ledger, 'Identical arithmetic and reduction operation counts'
            cases.append(dict(window=window, dimension=dim, query_heads=32, KV_heads=kv, tokens=32768,
                all_gradient_elements_byte_exact=True, compared_elements=elements,
                FP32_query_buffer_bytes_removed=q.numel()*4, BF16_query_buffer_bytes=q.numel()*2,
                transient_query_storage_saved_bytes=q.numel()*2,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del q,k,v,incoming,control,candidate,x,y,a,b
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    signal.alarm(0)
    result=dict(schema='root_query_BF16_storage32K_result_v1', passed=True, cases=cases,
        worker_seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256=plan['source_sha256'], new_arithmetic=False, numerical_qualification_inherited=False,
        fullmodel_qualified=False, fullcycle_qualified=False, quality_qualified=False, MFU=None,
        scope='Exact gradient storage equivalence to held original attention arithmetic; fullmodel fit and absolute gradients remain separate.')
    output.mkdir()
    with (output/'result.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run:
        assert args.plan and args.output
        run(args.plan,args.output)
    else:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
