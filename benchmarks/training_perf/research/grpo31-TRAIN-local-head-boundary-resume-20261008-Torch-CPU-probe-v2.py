"""Defaults-off actual CPU API/checkpoint check of the frozen unit-head hook body."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = HERE / 'grpo31-TRAIN-local-head-boundary-resume-20261008-worker-v1.py'
WORKER_SHA = '59fdd311064a2510f1dc41a4f6096d724341d4b1d0a8ba4ff2ee7d2546a29ed6'
TRAINING = ROOT / 'benchmarks/resum_training.py'
TRAINING_SHA = '09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    started = time.monotonic()
    require(args.output is not None and args.output.resolve().parent == HERE and not args.output.exists()
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('OPENBLAS_NUM_THREADS') == '1'
            and len(os.sched_getaffinity(0)) == 1, 'Fresh explicitly allocated CPU-only API probe required')
    require(sha(WORKER) == WORKER_SHA and sha(TRAINING) == TRAINING_SHA, 'Frozen actual worker/original objective')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU API30s')))
    signal.alarm(30)
    tree = ast.parse(WORKER.read_text())
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    variant_loop = next(node for node in run.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'variant')
    row_loop = next(node for node in variant_loop.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'row')
    start = next(index for index, node in enumerate(row_loop.body)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'raw_outputs')
    stop = next(index for index, node in enumerate(row_loop.body)
                if isinstance(node, ast.Expr) and ast.unparse(node.value).startswith('require(cast_verified,'))
    arguments = ast.parse('def probe(torch, TorchFunctionMode, selected_logprobs, h, weight, variant, ids, positions): pass').body[0].args
    body = copy.deepcopy(row_loop.body[start:stop + 1])
    body.append(ast.parse('return values, len(raw_outputs)').body[0])
    function = ast.FunctionDef(name='probe', args=arguments, body=body, decorator_list=[])
    namespace = {'require': require}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(WORKER), 'exec'), namespace)
    import torch
    from torch.overrides import TorchFunctionMode
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    from resum_training import selected_logprobs
    torch.set_num_threads(1)
    rows = []
    for variant in ('original_BF16_control', 'FP32_head_TF32_off_BF16_input_gradient'):
        h = torch.tensor([[.25, -.5, 1., .125]], dtype=torch.bfloat16, requires_grad=True)
        w = torch.tensor([[.5, -.25, .125, .75], [-.125, .25, -.5, 1.], [.75, .5, -.25, -.125]], dtype=torch.bfloat16)
        weight = w if variant == 'original_BF16_control' else w.float()
        ids = torch.tensor([0, 1], dtype=torch.long)
        positions = torch.tensor([1], dtype=torch.long)
        values, count = namespace['probe'](torch, TorchFunctionMode, selected_logprobs, h, weight, variant, ids, positions)
        require(bool(torch.count_nonzero(values['gH_BF16']))
                and bool(torch.count_nonzero(values['gZ_before_float_backward_cast_FP32'])),
                'Actual nonzero incoming-unit objective backward required')
        rows.append({'variant': variant, 'actual_head_calls': count,
                     'local_pre_dtype': str(values['local_pre_logits'].dtype),
                     'gZ_before_cast_dtype': str(values['gZ_before_float_backward_cast_FP32'].dtype),
                     'gZ_after_cast_dtype': str(values['gZ_after_float_backward_cast'].dtype),
                     'gH_dtype': str(values['gH_BF16'].dtype), 'finite_original_backward': True})
    report = {'schema': 'grpo31_actual_Torch_CPU_checkpoint_hook_API_probe_v2', 'status': 'PASS',
              'worker': {'path': str(WORKER), 'sha256': WORKER_SHA},
              'original_selected_source': {'path': str(TRAINING), 'sha256': TRAINING_SHA},
              'actual_worker_loop_body_extracted_unchanged': True, 'Torch_version': torch.__version__,
              'rows': rows, 'GPU_calls': 0, 'model_operand_reads': 0, 'actual_model_numerical_qualification': False,
              'literal_floating_rounding_derivative_claim': False,
              'nonzero_original_unit_incoming_backward_verified': True,
              'CPU_affinity': sorted(os.sched_getaffinity(0)), 'peak_RSS_bytes': int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))) * 1024,
              'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'wall_seconds': time.monotonic() - started}
    require(report['peak_RSS_bytes'] <= 768 * 2**20 and report['wall_seconds'] <= 30, 'Declared actual API probe cost cap')
    with args.output.open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'PASS', 'rows': rows, 'wall_seconds': report['wall_seconds']}))
    signal.alarm(0)


if __name__ == '__main__':
    main()
