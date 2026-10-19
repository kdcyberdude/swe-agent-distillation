"""Bounded native Gemma fusion tests before a global precision-cast policy trial."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from types import SimpleNamespace

import inference_31b_cast_bounds as bounds
from inference_31b_norm_determinism import numerical_report, sha

OPERATIONS = ('gelu', 'residual', 'embedding', 'qkv_local', 'qkv_full')
NATIVE_FILES = ('ir/ops/layernorm.py', 'model_executor/layers/activation.py',
                'model_executor/layers/rotary_embedding/common.py')
PREFIX = 'model.language_model.layers.'
WEIGHTS = dict(input=PREFIX+'15.input_layernorm.weight', post=PREFIX+'15.post_feedforward_layernorm.weight',
               scalar=PREFIX+'15.layer_scalar', qlocal=PREFIX+'15.self_attn.q_norm.weight',
               klocal=PREFIX+'15.self_attn.k_norm.weight', qfull=PREFIX+'35.self_attn.q_norm.weight',
               kfull=PREFIX+'35.self_attn.k_norm.weight')


def extract(source, class_name, name):
    import torch
    import torch.nn.functional as F
    tree = ast.parse(source)
    parent = tree if class_name is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    matches = [n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError('Require exactly one native function')
    node = matches[0]; node.decorator_list = []
    namespace = dict(torch=torch, Tensor=torch.Tensor, F=F, current_platform=SimpleNamespace(is_rocm=lambda: False))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), '<native_'+name+'>', 'exec'), namespace)
    return namespace[name]


def native_operations(root):
    import torch
    rms = extract((root/NATIVE_FILES[0]).read_text(), None, 'rms_norm')
    gelu = extract((root/NATIVE_FILES[1]).read_text(), 'GeluAndMul', 'forward_native')
    rope = extract((root/NATIVE_FILES[2]).read_text(), 'ApplyRotaryEmb', 'forward_static')
    def residual(x, residual, weight, next_weight, scalar):
        state = (rms(x, weight, 1e-6)+residual)*scalar
        return state, rms(state, next_weight, 1e-6)
    def embedding(x, weight):
        return (rms(x*math.sqrt(5376), weight, 1e-6),)
    def packed(x, qweight, kweight, cos, sin, head, kvheads, rotary):
        q, k, v = x.split((32*head, kvheads*head, kvheads*head), -1)
        outputs = []
        for value, heads, weight in ((q, 32, qweight), (k, kvheads, kweight), (v, kvheads, None)):
            norm = rms(value.reshape(-1, heads, head), weight, 1e-6)
            outputs.append(torch.cat((rope(norm[..., :rotary], cos, sin), norm[..., rotary:]), -1) if weight is not None else norm)
        return tuple(outputs)
    gelu_instance = SimpleNamespace(approximate='tanh')
    return dict(gelu=lambda x: (gelu(gelu_instance, x),), residual=residual,
                embedding=embedding, qkv_local=packed, qkv_full=packed)


def arguments(name, fixture, batch, capture, weights):
    import torch
    head, kvheads, rotary = (256, 16, 256) if name == 'qkv_local' else (512, 4, 128)
    width = 43008 if name == 'gelu' else ((32+2*kvheads)*head if name.startswith('qkv') else 5376)
    generator = torch.Generator().manual_seed(42+width)
    if fixture == 'proxy':
        x = capture.repeat(batch, math.ceil(width/capture.shape[-1]))[:, :width].contiguous()
    else:
        x = (torch.randn(batch, width, generator=generator)*torch.pow(2., torch.randint(-6, 7, (batch, 1), generator=generator))).to(torch.bfloat16)
    if name == 'gelu':
        x = x.clone(); x[..., :21504].clamp_(-12., 12.)
        return (x,)
    if name == 'residual':
        # Include cancellation and a separately represented BF16 residual.
        residual = torch.roll(x, 1, -1).clone(); residual[::2] = -x[::2]
        return x, residual, weights['post'], weights['input'], weights['scalar']
    if name == 'embedding':
        return x, weights['input']
    if name == 'qkv_full':
        x[:, (32+kvheads)*head:] = x[:, 32*head:(32+kvheads)*head]
    positions = torch.tensor((0, 8191, 32767), dtype=torch.float64).repeat(math.ceil(batch/3))[:batch]
    theta = 10000 if head == 256 else 1e6
    frequencies = theta**(-torch.arange(0, rotary, 2, dtype=torch.float64)/rotary)
    angles = positions[:, None]*frequencies[None, :]
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
    suffix = 'local' if head == 256 else 'full'
    return x, weights['q'+suffix], weights['k'+suffix], cos, sin, head, kvheads, rotary


def scalar_checks(name, args, ideals):
    """Independent Python math.fsum/tanh checks at the first output head/row."""
    values = [x.detach().double().cpu() if hasattr(x, 'detach') else x for x in args]
    def norm(row, w):
        scale = 1/math.sqrt(math.fsum(v*v for v in row)/len(row)+1e-6)
        return [v*scale*(1 if w is None else float(w[i])) for i, v in enumerate(row)]
    if name == 'gelu':
        row = values[0][0].tolist(); h = len(row)//2
        refs = [[.5*g*(1+math.tanh(math.sqrt(2/math.pi)*(g+.044715*g**3)))*u for g, u in zip(row[:h], row[h:], strict=True)]]
    elif name == 'residual':
        x, residual, w, next_w, scalar = values
        state = [(a+b)*float(scalar[0]) for a, b in zip(norm(x[0].tolist(), w), residual[0].tolist(), strict=True)]
        refs = [state, norm(state, next_w)]
    elif name == 'embedding':
        refs = [norm([v*math.sqrt(5376) for v in values[0][0].tolist()], values[1])]
    else:
        x, qw, kw, cos, sin, head, kvheads, rotary = values; row = x[0].tolist(); refs = []
        for offset, weight in ((0, qw), (32*head, kw), ((32+kvheads)*head, None)):
            ref = norm(row[offset:offset+head], weight)
            if weight is not None:
                a, b = ref[:rotary//2], ref[rotary//2:rotary]
                c, s = cos[0].tolist(), sin[0].tolist()
                ref = [v*t-z*u for v, z, t, u in zip(a, b, c, s, strict=True)]+[z*t+v*u for v, z, t, u in zip(a, b, c, s, strict=True)]+ref[rotary:]
            refs.append(ref)
    checks = []
    for output, ref in zip(ideals, refs, strict=True):
        row = output.reshape(-1, output.shape[-1])[0].detach().cpu()
        for column in (0, len(ref)//2, len(ref)-1):
            error = abs(float(row[column])-ref[column]); tolerance = 1e-12*max(1., abs(ref[column]))
            if error > tolerance:
                raise ValueError('FP64 reference disagrees with independent Python scalar')
            checks.append(dict(column=column, absolute_error=error, tolerance=tolerance))
    return checks


def codegen_fusion_flags(cache):
    flags = []
    for path in cache.rglob('*.py'):
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if isinstance(key, ast.Constant) and key.value == 'enable_fp_fusion' and isinstance(value, ast.Constant):
                        flags.append(dict(source=str(path.relative_to(cache)), enabled=value.value, sha256=sha(path)))
    return flags


def worker(spec, output, mode, cpu=False):
    import importlib.util
    import torch
    from safetensors import safe_open
    from torch._inductor import config, metrics
    emulate = mode == 'emulate'
    if config.emulate_precision_casts != emulate:
        raise ValueError('Wrong native precision-cast policy')
    torch.set_num_threads(1)
    root = Path(importlib.util.find_spec('vllm').origin).parent
    if {name: sha(root/name) for name in NATIVE_FILES} != spec['native_sha256']:
        raise ValueError('Installed native sources changed')
    if sha(Path('/inputs/layer15.pt')) != spec['input_sha256'] or sha(Path('/model/config.json')) != spec['model_config_sha256']:
        raise ValueError('Retained model/input changed')
    if not cpu:
        from inference_adk_qat_attention_probe import validate_device_identity
        if os.environ.get('CUDA_VISIBLE_DEVICES') != spec['gpu_uuid']:
            raise ValueError('Require exact leased GPU')
        prop = torch.cuda.get_device_properties(0); validate_device_identity(prop, spec['gpu_uuid'])
        torch.cuda.set_per_process_memory_fraction(12*2**30/prop.total_memory, 0)
    device = 'cpu' if cpu else 'cuda'
    output.mkdir(exist_ok=False)
    capture = torch.load('/inputs/layer15.pt', map_location='cpu', weights_only=True)['native']
    if capture.shape != (1, 5376) or capture.dtype != torch.bfloat16:
        raise ValueError('Require retained BF16 down-projection proxy')
    with safe_open('/model/model.safetensors', framework='pt', device='cpu') as file:
        weights = {name: file.get_tensor(key) for name, key in WEIGHTS.items()}
    if any(w.dtype != torch.bfloat16 for w in weights.values()) or weights['scalar'].shape != (1,):
        raise ValueError('Preserve actual checkpoint BF16 weights/scalar')
    functions = native_operations(root)
    functions = {name: torch.compile(fn, fullgraph=True, **({'backend': 'eager'} if cpu else {})) for name, fn in functions.items()}
    metrics.reset(); reports = []; started = time.monotonic()
    with torch.inference_mode():
        for name in OPERATIONS:
            for fixture in ('proxy', 'stress'):
                for batch in ((1,) if cpu else (1, 512, 2048)):
                    args = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in arguments(name, fixture, batch, capture, weights))
                    ideals, intervals = getattr(bounds, 'qkv' if name.startswith('qkv') else name)(*args)
                    checks = scalar_checks(name, args, ideals)
                    actual = functions[name](*args); repeated = functions[name](*args)
                    # Uncompiled native BF16 semantics are a separate diagnostic.
                    eager = native_operations(root)[name](*args)
                    outputs = []
                    for value, other, eager_value, ideal, (low, high) in zip(actual, repeated, eager, ideals, intervals, strict=True):
                        report = numerical_report(value, ideal, low, high)
                        report.update(repeat_exact=torch.equal(value, other), eager_equal_elements=int((value == eager_value).sum()),
                                      eager_max_absolute_difference=float((value.float()-eager_value.float()).abs().max()),
                                      sha256=hashlib.sha256(value.cpu().contiguous().view(torch.uint16).numpy().tobytes()).hexdigest())
                        outputs.append(report)
                    passed = all(r['passed'] and r['repeat_exact'] for r in outputs)
                    row = dict(operation=name, fixture=fixture, batch=batch, outputs=outputs, scalar_checks=checks, passed=passed)
                    reports.append(row)
                    with (output/'cases.jsonl').open('a') as stream:
                        stream.write(json.dumps(row)+'\n')
                    if not passed:
                        torch.save(dict(arguments=args, actual=actual, ideals=ideals, intervals=intervals), output/'first_failure.pt')
                        raise ValueError('Native fusion numerical/repeat check failed; tensors preserved')
                    del args, ideals, intervals, actual, repeated, eager, value, other, eager_value, ideal, low, high
                    if not cpu:
                        torch.cuda.empty_cache()
    flags = [] if cpu else codegen_fusion_flags(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
    if not cpu and (metrics.generated_kernel_count <= 0 or not flags or any(r['enabled'] != (not emulate) for r in flags)):
        raise ValueError('Missing or wrong actual generated fusion policy')
    if config.emulate_precision_casts != emulate:
        raise ValueError('Native policy changed during execution')
    result = dict(passed=all(r['passed'] for r in reports), completed_cases=len(reports), mode=mode, CPU_only=cpu,
                  torch_version=torch.__version__, emulate_precision_casts=config.emulate_precision_casts,
                  generated_kernels=metrics.generated_kernel_count, fusion_flags=flags, wall_seconds=time.monotonic()-started,
                  GPU_UUID=None if cpu else spec['gpu_uuid'], max_reserved_GiB=0 if cpu else torch.cuda.max_memory_reserved()/2**30,
                  model_quality_qualified=False, sustained_50pct_qualified=False)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


def launch(spec, output):
    from gpu_queue import UUIDS
    if spec['gpu_uuid'] != UUIDS[spec['gpu']] or os.environ.get('CUDA_VISIBLE_DEVICES') != spec['gpu_uuid']:
        raise ValueError('Require exact GPU lease')
    for path, digest in spec['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Pinned diagnostic source changed')
    if subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip() != spec['image_id']:
        raise ValueError('Native image changed')
    work = Path(spec['work']); work.mkdir(exist_ok=False); output.mkdir(parents=True, exist_ok=False)
    (work/'spec.json').write_text(json.dumps(spec, indent=2)+'\n')
    container = spec['container']; results = {}; old = signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for mode in ('default', 'emulate'):
            (work/mode).mkdir()
            command = ['docker', 'run', '--rm', '--name', container, '--network', 'none', '--gpus', 'device='+spec['gpu_uuid'], '--cpus', '2', '--memory', '8g', '--memory-swap', '8g', '--shm-size', '512m', '--pids-limit', '512', '--workdir', '/work']
            for src, dst in ((spec['bundle'], '/code'), (spec['model'], '/model'), (spec['inputs'], '/inputs')):
                command += ['--mount', f'type=bind,src={src},dst={dst},readonly']
            command += ['--mount', f'type=bind,src={work},dst=/work']
            env = dict(CUDA_VISIBLE_DEVICES=spec['gpu_uuid'], PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1',
                       TORCHINDUCTOR_DETERMINISTIC='0', TORCHINDUCTOR_BATCH_INVARIANT='0', TORCHINDUCTOR_EMULATE_PRECISION_CASTS=str(int(mode == 'emulate')),
                       TORCHINDUCTOR_CACHE_DIR='/work/'+mode+'/inductor', TRITON_CACHE_DIR='/work/'+mode+'/triton', CUDA_CACHE_PATH='/work/'+mode+'/cuda', XDG_CACHE_HOME='/work/'+mode+'/cache')
            for key, value in env.items():
                command += ['-e', key+'='+value]
            command += ['--entrypoint', '/usr/bin/python3', spec['image'], '/code/'+Path(__file__).name, '--worker', '--spec', '/work/spec.json', '--output', '/work/'+mode+'/results', '--mode', mode]
            with (output/(mode+'.log')).open('x') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=360)
            results[mode] = json.loads((work/mode/'results/result.json').read_text())
        (output/'completion.json').write_text(json.dumps(dict(passed=all(r['passed'] for r in results.values()), workers=results,
            model_quality_qualified=False, sustained_50pct_qualified=False), indent=2)+'\n')
    finally:
        subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=15)
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true'); parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('default', 'emulate'))
    args = parser.parse_args(); spec = json.loads(args.spec.read_text())
    worker(spec, args.output, args.mode, args.cpu) if args.worker else launch(spec, args.output)
