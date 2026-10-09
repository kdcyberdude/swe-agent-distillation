"""Stdlib-only admission/byte-comparison proof; no fixture or kernel execution."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'e2b_paired_mul_operation_resume_20261008.py'


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    checks = []
    def check(value, name):
        if not value:
            raise AssertionError(name)
        checks.append(name)
    def rejects(call, name):
        try:
            call()
        except (ValueError, KeyError):
            checks.append(name)
            return
        raise AssertionError(name + ' did not reject')
    spec = importlib.util.spec_from_file_location('_paired_mul_source_proof', WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    check('torch' not in sys.modules and 'triton' not in sys.modules, 'worker import is framework-free')
    plans = [HERE / ('e2b-paired-mul-operation-resume-20261008-' + arch + '-preparation-v1.json')
             for arch in ('sm89', 'sm120')]
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / 'never-created'
        common = [sys.executable, str(WORKER), '--output', str(output)]
        result = subprocess.run(common, capture_output=True, text=True, check=True)
        check(json.loads(result.stdout) == {'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
              'tensor_payload_reads': 0, 'automatic_promotion': False} and not output.exists(),
              'default-off requires no plan/framework/output')
        for path in plans:
            result = subprocess.run([*common, '--plan', str(path), '--run'], capture_output=True, text=True)
            check(result.returncode != 0 and 'no root GPU admission' in result.stderr and not output.exists(),
                  path.stem + ' held run rejects before framework/output')
    a = b'\x80\x3f\x00\x00\x80\xbf\x80\x00'
    check(module.exact_bytes(a, a), 'synthetic represented BF16 control full bytes equal')
    check(not module.exact_bytes(a, a[:-1]), 'truncated synthetic control rejected')
    check(not module.exact_bytes(a, b'\x80\x3f\x00\x80\x80\xbf\x80\x00'),
          'signed-zero bit difference retained')
    large = bytearray((1 << 20) + 8)
    changed = bytearray(large)
    changed[-1] = 1
    check(module.exact_bytes(large, large) and not module.exact_bytes(large, changed),
          'full comparison observes mismatch after first chunk; no sampling')
    check(module.exact_bytes(memoryview(a), bytearray(a)), 'byte comparator accepts represented buffer views')
    shape = module.SHAPE
    original = {'shape': shape, 'stride': [math.prod(shape), 6144, 1], 'dtype': 'torch.bfloat16',
                'device': 'cuda:2', 'requires_grad': False}
    case = {'module': 'module.text_model.layers.0.mlp', 'shape': shape, 'rank': 2, 'update': 1,
            'multiply_scale': 1., 'original_tensor_metadata': {name: copy.deepcopy(original) for name in module.ARRAYS}}
    tensors = {name: {'dtype': 'BF16', 'shape': shape, 'finite': True, 'elements': math.prod(shape)}
               for name in module.ARRAYS}
    module.checked_metadata(case, tensors)
    checks.append('synthetic full-size metadata contract admits without allocating tensor payload')
    singleton = copy.deepcopy(case)
    singleton['original_tensor_metadata']['gZ']['stride'][0] = 0
    module.checked_metadata(singleton, tensors)
    checks.append('equivalent singleton batch stride accepted')
    transpose = copy.deepcopy(case)
    transpose['original_tensor_metadata']['gZ']['stride'] = [math.prod(shape), 1, 7892]
    module.checked_metadata(transpose, tensors)
    checks.append('dense nonoverlapping original stride permits explicit packing')
    for field, value in [('shape', [1, 0, 6144]), ('rank', 1), ('update', 0), ('multiply_scale', 2.)]:
        bad = copy.deepcopy(case)
        bad[field] = value
        rejects(lambda bad=bad: module.checked_metadata(bad, tensors), 'wrong original case ' + field)
    for field, value in [('dtype', 'F32'), ('finite', False), ('elements', 1)]:
        bad = copy.deepcopy(tensors)
        bad['A'][field] = value
        rejects(lambda bad=bad: module.checked_metadata(case, bad), 'wrong serialized tensor ' + field)
    for stride, name in [([0, 0, 1], 'overlapping'), ([0, 6145, 1], 'gapped/unbounded')]:
        bad = copy.deepcopy(case)
        bad['original_tensor_metadata']['gZ']['stride'] = stride
        rejects(lambda bad=bad: module.checked_metadata(bad, tensors), 'unsupported original ' + name + ' stride')
    bad = copy.deepcopy(tensors)
    bad.pop('gA')
    rejects(lambda: module.checked_metadata(case, bad), 'missing original partial metadata')
    for path in plans:
        plan = json.loads(path.read_text())
        check(plan['capture_admission']['sha256'] == '9f5fd8e6b09130d0a67eb7dc14cd76768d216b1bf0334eade52d13fb5fa1944a'
              and plan['fixture']['sha256'] == '22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
              and not plan['dispatch_admitted'], path.stem + ' original capture pinned but GPU run held before assessment')
        plan['dispatch_admitted'] = True
        prior = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = plan['uuid']
        try:
            empty = copy.deepcopy(plan)
            empty['capture_admission'] = None
            empty['fixture'] = None
            rejects(lambda: module.admitted(empty), path.stem + ' null independent capture rejected before source/tensor reads')
            bad = copy.deepcopy(plan)
            bad['GPU_capability'] = [9, 0]
            rejects(lambda: module.admitted(bad), path.stem + ' wrong actual target tuple rejected')
        finally:
            if prior is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = prior
    tree = ast.parse(WORKER.read_text())
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    native = next(node for node in run.body if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Tuple)
                  and [item.id for item in node.targets[0].elts] == ['native_a', 'native_u'])
    check(ast.unparse(native.value) == "(gpu['gZ'] * gpu['U'], gpu['gZ'] * gpu['A'])",
          'native primitive control binds original gA/gU operand order')
    calls = [node for node in ast.walk(run) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward']
    check(len(calls) == 1 and [ast.unparse(value) for value in calls[0].args]
          == ["packed['gZ']", "packed['A']", "packed['U']"], 'candidate API operand order exact')
    check(module.LOADED == ('A', 'U', 'gZ', 'gA', 'gU') and 'G' not in module.LOADED and 'Z' not in module.LOADED,
          'only five needed arrays loaded; gate preactivation/product excluded')
    kernel_path = HERE / 'e2b_paired_mlp_mul_resume_20261008.py'
    kernel = kernel_path.read_text()
    check(hashlib.sha256(kernel.encode()).hexdigest() == 'c3560f254a573116a659201f7cde60805ff53f0f75eeee887392412b616257bc',
          'root frozen paired kernel pin unchanged')
    check("enable_fp_fusion=False" in kernel and kernel.count('.to(tl.float32)') == 3,
          'frozen source declares independent FP32 products and fusion disabled')
    check(len(os.sched_getaffinity(0)) == 2 and 'torch' not in sys.modules and 'triton' not in sys.modules,
          'exact two proof cores; no framework or kernel execution')
    elapsed = time.monotonic() - started
    check(elapsed < 110 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 2 * 1024**3,
          'bounded synthetic proof resource receipt')
    result = {'schema': 'e2b_paired_mul_operation_cpu_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'worker_sha256': module.sha(WORKER), 'proof_source_sha256': module.sha(__file__),
        'preparation_sha256': {str(path): module.sha(path) for path in plans},
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': elapsed,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'Torch_imports': 0, 'GPU_calls': 0, 'actual_fixture_payload_reads': 0, 'kernel_executions': 0,
        'synthetic_control': {'BF16_buffer_elements': 4, 'large_buffer_bytes': len(large),
                              'geometry_metadata_only': shape, 'actual_arithmetic_qualified': False},
        'scope': 'Admission/source/metadata/full-byte I/O boundaries only; actual native/candidate GPU products and original full partials remain unassessed.'}
    target = HERE / 'e2b-paired-mul-operation-resume-20261008-CPU-proof-v1.json'
    with target.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'sha256': module.sha(target),
                      'wall_seconds': elapsed, 'RSS_bytes': result['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
