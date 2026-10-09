"""Default-off raw source profile of selected fused-Norm/compact/pointer SFT.

Only passive forward scopes/scalars augment the selected arithmetic. Original
Chrome export remains; expensive FunctionEvent/table/stack decoding is skipped.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_pointer_profile_v2_resume_20261008 import PATCHES, DIAGNOSTIC_TABLE, fork_source, load, sha

CLASSES = {'Gemma4RMSNorm', 'Gemma4TextMLP', 'Gemma4TextDecoderLayer', 'Gemma4TextAttention',
           'Gemma4TextScaledWordEmbedding', 'Gemma4TextRotaryEmbedding', 'Gemma4TextModel',
           'LoRA', 'TextPolicy', 'Linear', 'GELUTanh'}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def restore_annotations(registry):
    for module, had_instance, prior in registry['originals']:
        if had_instance:
            module.forward = prior
        else:
            del module.forward
    registry['originals'].clear()
    registry['restored'] = True


def callable_source(original, cache):
    function = getattr(original, '__func__', original)
    code = getattr(function, '__code__', None)
    unwrapped = inspect.unwrap(function)
    unwrapped_code = getattr(unwrapped, '__code__', None)
    def metadata(current):
        if current is None:
            return None
        file = current.co_filename
        if file not in cache:
            cache[file] = sha(file) if Path(file).is_file() else None
        return {'file': file, 'first_line': current.co_firstlineno, 'function': current.co_name,
                'qualname': current.co_qualname, 'file_sha256': cache[file]}
    return {'actual_callable': metadata(code), 'unwrapped_callable': metadata(unwrapped_code)}


def install_annotations(policy, torch):
    registry = {'originals': [], 'module_calls': [], 'module_sources': {}, 'restored': False}
    source_cache = {}
    try:
        for name, module in policy.named_modules():
            if type(module).__name__ not in CLASSES:
                continue
            original = module.forward
            label = 'E2B/selected/module/' + name + '/' + type(module).__name__
            scalar = {key: getattr(module, key) for key in ('hidden_size', 'intermediate_size', 'in_features',
                      'out_features', 'eps', 'with_scale', 'layer_idx', 'scaling', 'sliding_window')
                      if isinstance(getattr(module, key, None), (int, float, bool, str))}
            registry['module_sources'][label] = {'module': name, 'class': type(module).__name__,
                'forward_source': callable_source(original, source_cache), 'scalar_attributes': scalar,
                'parameters': [{'name': key, 'shape': list(value.shape), 'stride': list(value.stride()),
                    'dtype': str(value.dtype), 'device': str(value.device), 'requires_grad': value.requires_grad}
                    for key, value in module.named_parameters(recurse=False)]}
            had_instance = 'forward' in module.__dict__
            prior = module.__dict__.get('forward')
            def observed(*args, _original=original, _label=label, **kwargs):
                rows = registry['module_calls']
                require(len(rows) < 8192, 'Bounded selected annotation registry exhausted')
                tensors = []
                def visit(value, path, depth):
                    require(depth <= 8, 'Bounded module input metadata depth exhausted')
                    if isinstance(value, torch.Tensor):
                        require(len(tensors) < 128, 'Bounded module tensor input metadata exhausted')
                        tensors.append({'argument': path, 'shape': list(value.shape), 'stride': list(value.stride()),
                            'dtype': str(value.dtype), 'device': str(value.device), 'requires_grad': value.requires_grad})
                    elif isinstance(value, (tuple, list)):
                        for index, item in enumerate(value):
                            visit(item, path + '/' + str(index), depth + 1)
                    elif isinstance(value, dict):
                        for key, item in value.items():
                            visit(item, path + '/' + str(key), depth + 1)
                for index, value in enumerate(args):
                    visit(value, 'args/' + str(index), 0)
                for key, value in kwargs.items():
                    visit(value, 'kwargs/' + str(key), 0)
                rows.append({'ordinal': len(rows), 'label': _label, 'input_metadata': tensors,
                             'grad_enabled': torch.is_grad_enabled()})
                with torch.profiler.record_function(_label):
                    return _original(*args, **kwargs)
            registry['originals'].append((module, had_instance, prior))
            module.forward = observed
    except BaseException:
        restore_annotations(registry)
        raise
    return registry


def export_annotations(registry, prof, output, rank):
    restore_annotations(registry)
    trace = output / f'rank{rank}.trace.json'
    require(rank == 2 and trace.is_file() and trace.stat().st_size <= 512 * 1024**2,
            'Chosen raw trace missing or exceeds512MiB')
    value = {'schema': 'e2b_selected_raw_source_attribution_v1', 'module_calls': registry['module_calls'],
        'module_sources': registry['module_sources'], 'raw_chrome_trace': trace.name,
        'raw_chrome_bytes': trace.stat().st_size, 'observer_methods_restored': registry['restored'],
        'tensor_values_captured': 0, 'tensor_references_retained_by_observer': 0,
        'FunctionEvent_decoding': False, 'key_averages_table': False, 'export_stacks': False,
        'scope': 'Live selected forward callables, scalar geometry/parameter/input metadata and raw scopes. Offline raw Chrome joins must preserve unmatched or ambiguous source/sequence/kernel attribution.'}
    encoded = json.dumps(value, indent=2, allow_nan=False).encode() + b'\n'
    require(len(encoded) <= 128 * 1024**2, 'Scalar companion exceeds128MiB')
    with (output / f'rank{rank}.source-attribution.json').open('xb') as stream:
        stream.write(encoded)


def admitted(plan):
    require(plan.get('dispatch_admitted') is True and plan['schema'] == 'e2b_selected_source_profile_plan_v1',
            'Selected source profile requires root admission')
    require(os.environ.get('WORLD_SIZE') == '6' and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids'],
            'Exact ordered six training UUIDs must be leased')
    require(plan['profile_rank'] == 2 and plan['profile_repetition'] == 1
            and plan['norm_arm'] == 'fused' and plan['norm_candidate_ranks'] == list(range(6)),
            'Selected profile rank/repetition/arithmetic scope differs')
    arguments = plan['sft_arguments']
    require(all(arguments[arguments.index(flag) + 1] == value for flag, value in
                [('--repeats', '1'), ('--profile-rank', '2'), ('--profile-repetition', '1')])
            and '--profile' in arguments and '--profile-shapes' in arguments
            and '--quality-inputs' not in arguments and '--export-adapters' not in arguments,
            'Exactly one chosen source profile without quality/export repetition required')
    for path, expected in plan['source_sha256'].items():
        require(sha(path) == expected, 'Pinned selected profile source changed: ' + path)
    return fork_source(Path(plan['sft_worker']).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
                          'tensor_payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.output, 'Declare admitted plan and output')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Selected profile170s worker cap')))
    signal.alarm(170)
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2, 512 * 1024**2))
    plan = json.loads(args.plan.read_text())
    source = admitted(plan)
    fork_sha = hashlib.sha256(source.encode()).hexdigest()
    require(fork_sha == plan['executed_source_fork_sha256'], 'Reviewed selected SFT fork differs')
    rank = int(os.environ['LOCAL_RANK'])
    norm = load(plan['norm_entry'], '_e2b_selected_profile_norm')
    prior_norm_load = norm.load
    patched, registries = [], []
    def observer(policy, torch):
        registry = install_annotations(policy, torch)
        registries.append(registry)
        return registry
    def pointer_dispatch(module, path, namespace):
        prior = module.load
        patched.append((module, prior))
        def pointer_load(source_path, name):
            if str(source_path) != plan['sft_worker']:
                return prior(source_path, name)
            worker = ModuleType(name)
            worker.__file__ = plan['sft_worker']
            worker.__dict__.update(_install_profile_annotations=observer, _export_profile_annotations=export_annotations)
            sys.modules[name] = worker
            exec(compile(source, plan['sft_worker'] + ':selected_profile_source_fork', 'exec'), worker.__dict__)
            return worker
        module.load = pointer_load
        return module
    def norm_load(path, name):
        module = prior_norm_load(path, name)
        if str(path) != plan['composition_entry']:
            return module
        prior = module.load
        patched.append((module, prior))
        def composition_load(path, name):
            loaded = prior(path, name)
            return pointer_dispatch(loaded, path, name) if str(path) == plan['pointer_wrapper'] else loaded
        module.load = composition_load
        return module
    norm.load = norm_load
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 2:
        with (args.output / 'executed-sft-source-fork.py').open('x') as stream:
            stream.write(source)
    sys.argv = [plan['norm_entry'], '--plan', str(args.plan), '--output', str(args.output), '--norm-arm', 'fused', '--run']
    completed = False
    try:
        norm.main()
        completed = True
    finally:
        for registry in registries:
            if not registry['restored']:
                restore_annotations(registry)
        norm.load = prior_norm_load
        for module, prior in reversed(patched):
            module.load = prior
        trace_files = sorted(path.name for path in args.output.glob('rank*.trace.json'))
        require(not completed or len(registries) == (1 if rank == 2 else 0),
                'Exactly rank2/update1 may install one annotation registry')
        require(not completed or (trace_files == ['rank2.trace.json']
                and (args.output / 'rank2.trace.json').stat().st_size <= 512 * 1024**2),
                'Only bounded rank2 raw trace may be exported')
        witness = {'schema': 'e2b_selected_source_profile_runtime_v1', 'rank': rank, 'completed': completed,
            'plan_sha256': sha(args.plan), 'entry_sha256': sha(__file__), 'original_SFT_source_sha256': sha(plan['sft_worker']),
            'executed_source_fork_sha256': fork_sha, 'selected_norm_arm': 'fused', 'selected_compact_pointer': True,
            'profile_rank': 2, 'profile_repetition': 1, 'record_shapes': True, 'with_stack': True,
            'forward_annotation_registries': len(registries), 'all_observer_methods_restored': all(r['restored'] for r in registries),
            'norm_loader_restored': norm.load is prior_norm_load, 'patched_nested_loader_count': len(patched),
            'all_nested_loaders_restored': all(module.load is prior for module, prior in patched),
            'backward_hooks': 0, 'observer_tensor_clones': 0, 'observer_tensor_references': 0,
            'FunctionEvent_decoding': False, 'key_averages_table': False, 'export_stacks': False,
            'PM_counter_sampling': False, 'PM_separate_dependency': plan['PM_separate_dependency'],
            'worker_wall_seconds': time.monotonic() - began, 'automatic_promotion': False,
            'performance_evidence': False, 'quality_evidence': False}
        with (args.output / f'selected-profile-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)
            stream.write('\n')
    require(time.monotonic() - began <= 170, 'Selected profile exceeded frozen worker budget')
    signal.alarm(0)


if __name__ == '__main__':
    main()
