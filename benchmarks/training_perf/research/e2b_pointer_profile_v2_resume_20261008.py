"""Default-off source-attribution profile of the frozen shared QK/dP path.

The frozen pointer-product wrapper still installs its admitted arithmetic. Its
SFT import alone is replaced by an explicitly pinned instrumentation source fork.
Passive forward scopes and raw shapes/stacks identify residual mul/pow/copy work.
FunctionEvent decoding/table construction is deliberately skipped.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
PATCHES = (
    ('        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n',
     '        _profile_annotations = _install_profile_annotations(policy, torch) if profiled else None\n'
     '        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n'),
    ('record_shapes=args.profile_shapes) if profiled else nullcontext()',
     'record_shapes=args.profile_shapes, with_stack=True) if profiled else nullcontext()'),
    ('        gradient_start = time.perf_counter()\n',
     '        if profiled:\n'
     '            _export_profile_annotations(_profile_annotations, prof, args.output, rank)\n'
     '        gradient_start = time.perf_counter()\n'))
DIAGNOSTIC_TABLE = ('            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(\n'
                    '                sort_by="self_cuda_time_total", row_limit=35))\n')
CLASSES = {'Gemma4RMSNorm', 'Gemma4TextMLP', 'Gemma4TextDecoderLayer',
           'Gemma4TextAttention', 'Gemma4TextScaledWordEmbedding',
           'Gemma4TextRotaryEmbedding', 'Gemma4TextModel', 'LoRA', 'TextPolicy'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fork_source(source):
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise ValueError('The exact profiling instrumentation seam changed')
        source = source.replace(old, new, 1)
    if source.count(DIAGNOSTIC_TABLE) != 1:
        raise ValueError('The original diagnostic table seam changed')
    return source.replace(DIAGNOSTIC_TABLE, '', 1)


def install_annotations(policy, torch):
    originals, rows = [], []
    for name, module in policy.named_modules():
        if type(module).__name__ not in CLASSES:
            continue
        original = module.forward
        label = 'E2B/module/' + name + '/' + type(module).__name__
        def observed(*args, _original=original, _label=label, **kwargs):
            if len(rows) >= 4096:
                raise RuntimeError('Bounded annotation registry exhausted')
            # Store scalars only; never retain a tensor or inspect its values.
            tensors = [value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)]
            rows.append({'ordinal': len(rows), 'label': _label,
                'input_metadata': [{'shape': list(value.shape), 'stride': list(value.stride()),
                    'dtype': str(value.dtype), 'device': str(value.device)} for value in tensors],
                'grad_enabled': torch.is_grad_enabled()})
            with torch.profiler.record_function(_label):
                return _original(*args, **kwargs)
        originals.append((module, original))
        module.forward = observed
    return originals, rows


def export_annotations(registry, prof, output, rank):
    originals, rows = registry
    for module, original in originals:
        module.forward = original
    (output / f'rank{rank}.source-attribution.json').write_text(json.dumps({
        'schema': 'e2b_pointer_raw_source_attribution_v2', 'module_calls': rows,
        'raw_chrome_trace': f'rank{rank}.trace.json', 'tensor_values_captured': 0,
        'tensor_references_retained_by_observer': 0, 'FunctionEvent_decoding': False,
        'key_averages_table': False, 'export_stacks': False,
        'scope': 'Scalar-only module metadata. Shapes/types/strides/sequence/module/Python events, when present, are read offline from the raw Chrome trace.'},
        indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'decision': plan['decision']}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('Profiling preparation has no GPU dispatch admission')
    if (os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['uuids']
            or os.environ.get('WORLD_SIZE') != '6'):
        raise ValueError('Diagnostic requires the ordered six exclusively leased GPUs')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned profiling source changed: ' + path)
    source = fork_source(Path(plan['sft_worker']).read_text())
    fork_sha = hashlib.sha256(source.encode()).hexdigest()
    if fork_sha != plan['executed_source_fork_sha256']:
        raise ValueError('Declared SFT instrumentation fork differs')
    wrapper = load(plan['pointer_wrapper'], '_e2b_profile_frozen_pointer_wrapper')
    original_load = wrapper.load
    def fork_load(path, name):
        if str(path) != plan['sft_worker']:
            return original_load(path, name)
        module = ModuleType(name)
        module.__file__ = plan['sft_worker']
        module.__dict__.update(_install_profile_annotations=install_annotations,
                               _export_profile_annotations=export_annotations)
        sys.modules[name] = module
        exec(compile(source, plan['sft_worker'] + ':profile_source_fork', 'exec'), module.__dict__)
        return module
    wrapper.load = fork_load
    sys.argv = [plan['pointer_wrapper'], '--plan', str(args.plan), '--output', str(args.output),
                '--arm', 'pointer', '--run']
    witness = {'schema': 'e2b_pointer_source_profile_runtime_v2', 'plan_sha256': sha(args.plan),
        'entry_source_sha256': sha(Path(__file__)), 'original_SFT_source_sha256': sha(plan['sft_worker']),
        'executed_source_fork_sha256': fork_sha, 'arm': 'pointer', 'profile_rank': 2,
        'profile_repetition': 1, 'record_shapes': True, 'with_stack': True,
        'backward_hooks': 0, 'observer_tensor_clones': 0, 'FunctionEvent_decoding': False,
        'key_averages_table': False, 'export_stacks': False, 'completed': False}
    try:
        wrapper.main()
        witness['completed'] = True
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        rank = os.environ['LOCAL_RANK']
        witness['rank'] = int(rank)
        (args.output / f'profile-source-runtime-rank{rank}.json').write_text(
            json.dumps(witness, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
