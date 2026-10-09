"""Bounded source-only bridge audit, preserving actual failed numerical gates."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def pin(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    start = time.monotonic()
    facade_path = HERE / 'sft31_ignored_frozen_source_facade_resume_20261009_v2.py'
    spec = importlib.util.spec_from_file_location('source_bridge', facade_path)
    facade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(facade)
    native = facade.NATIVE.read_text()
    changed = facade.native_source(native)
    draft = HERE / 'sft31-layer-backward-native-v1.draft.py'
    assert changed == draft.read_text(), 'Current source + selectors differs from retained CUDA-tested draft'
    loader = facade.LOADER.read_text()
    tree = ast.parse(loader)
    init_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'init_policy')
    init_source = '\n'.join(loader.splitlines()[init_node.lineno - 1:init_node.end_lineno])
    init_candidate = facade.initializer_source(init_source)
    assert init_candidate.replace(facade.OWNER_SHARD, facade.ORIGINAL_SHARD, 1).replace(
        facade.OWNER_END, facade.ORIGINAL_END, 1) == init_source
    # Execute the actual source selector functions without importing Torch/model code.
    selected_tree = ast.parse(changed)
    selected_nodes = [n for n in selected_tree.body if isinstance(n, ast.FunctionDef)
                      and n.name in ('set_native_layer_backward_owner', 'native_marlin_fixed_base')]
    assert len(selected_nodes) == 2
    calls = []
    class Apply:
        def __init__(self, name): self.name = name
        def apply(self, *args): calls.append((self.name, args)); return self.name
    def require(ok, message):
        if not ok: raise ValueError(message)
    namespace = {'_LAYER_BACKWARD_OWNER': None, '_METRICS': {'native_forward_calls': 0},
                 'require': require, 'NativeMarlinFixedBase': Apply('original')}
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(facade_path), 'exec'), namespace)
    assert namespace['native_marlin_fixed_base']('x', 'w', 's') == 'original'
    namespace['set_native_layer_backward_owner'](Apply('owner'))
    assert namespace['native_marlin_fixed_base']('x', 'w', 's') == 'owner'
    try: namespace['set_native_layer_backward_owner'](Apply('second'))
    except ValueError: pass
    else: raise AssertionError('Second owner admitted')
    namespace['_LAYER_BACKWARD_OWNER'] = None
    namespace['_METRICS']['native_forward_calls'] = 1
    try: namespace['set_native_layer_backward_owner'](Apply('late'))
    except ValueError: pass
    else: raise AssertionError('Late owner admitted')
    for bad in (native.replace('_CPU_INPUT_LAYOUT_LAYER = None', '_CPU_INPUT_LAYOUT_LAYER = 0'),
                native + '\n'):
        try: facade.native_source(bad)
        except ValueError: pass
        else: raise AssertionError('Unpinned source admitted')
    old_path = HERE / 'sft31-layer-owner-checkpoint-readout-v1.json'
    old = json.loads(old_path.read_text())
    failures = [{'rank': r['rank'], 'case': r['case'], 'name': name,
                 'relative_l2': v['relative_l2'], 'cosine': v['cosine'],
                 'max_error_over_reference_rms': v['max_error_over_reference_rms']}
                for r in old['rank_cases'] for name, v in r['metrics'].items()
                if not v['numerically_qualified']]
    assert old['numerical_qualification'] is False and len(failures) == 5
    api = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/tensor/_api.py'
    api_source = api.read_text()
    local_node = next(n for n in ast.walk(ast.parse(api_source))
                      if isinstance(n, ast.FunctionDef) and n.name == 'from_local')
    local_source = '\n'.join(api_source.splitlines()[local_node.lineno - 1:local_node.end_lineno])
    coercion = '''        device_type = device_mesh.device_type

        # convert the local tensor to desired device base on device mesh's device_type
        if device_type != local_tensor.device.type and not local_tensor.is_meta:
            local_tensor = local_tensor.to(device_type)'''
    assert coercion in local_source
    profile_path = HERE / 'sft31-complete-update-collective-contract-resume-20261009-result-v1.json'
    result = {
        'schema': 'sft31-ignored-frozen-current-source-bridge-v1',
        'status': 'SOURCE_BRIDGE_EARNED_RUNTIME_NUMERICAL_ADMISSION_HELD',
        'native_current_plus_three_selector_seams_equals_retained_draft': True,
        'loader_inverse_entire_original_initializer': True,
        'executed_original_and_owner_dispatch_and_second_late_source_rejections': True,
        'from_local_CPU_to_CUDA_local_only_coercion_source': coercion,
        'unchanged_contract': ['original NativeMarlin W4 forward', 'original dense BF16 frozen input VJP',
            'no frozen weight VJP', 'original seed7 full-global LoRA A/B loading',
            'tied embedding/head and strict assign state load', 'original FSDP LoRA sharding and reductions'],
        'retained_actual_scope': {'status': old['status'], 'numerical_qualification': False,
            'failed_original_metrics': failures, 'original_tolerances': old['tolerances_predeclared'],
            'interpretation': 'Actual two-layer gather/lifetime execution exists; strict numerical gate stays failed.'},
        'candidate_lifetime': {'dense_shard_residency': 'Original frozen BF16 local DTensor shards only',
            'prepared_packed_residency': 'Current hostmapped/hot7 policy, not FULL60 compressed ownership',
            'backward_full_owner': 'One layer at a time; original descending layer-output entry gather',
            'additional_max_full_layer_bytes': 1068039168,
            'gather_unpack_transient_copies': 'Need actual GPU allocation gate; max full layer excludes staging copies'},
        'logical_elimination_hypothesis': 'One frozen dense forward gather pass can be omitted; backward still gathers original BF16 W. No actual gain or wire-byte claim.',
        'next_gate': {'allocation': 'Six GPUs exclusive after owned GPU0 collector releases',
            'decision': 'Current CUDA DTensor local upload/state + two actual layers4/5 ignored-frozen ownership, preserved numerical thresholds.',
            'reuse': 'Old represented two-layer inputs/nonzero LoRA state/FP64 operand diagnostics only where exact contracts match; no new fullmodel/scoring.',
            'cost_reference': 'Old component worker C0/66.756253s with300s queue bound; a smaller bound needs prospective export/source-cost justification.',
            'no_fullmodel_before': ['actual local CUDA upload/state identities', 'FSDP ignored parameter roles',
                'saved-DTensor nonreentrant checkpoint slots', 'owner gather/release order and caps',
                'original numerical gate qualification']},
        'evidence': [pin(p) for p in [facade_path, Path(__file__), facade.NATIVE, facade.LOADER,
            facade.OWNER, facade.FACTORY25, draft, old_path, api, profile_path,
            HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-CPU-failure-v1.json',
            HERE / 'sft31-layer-owner-lora-fp64-readout-v2.json',
            HERE / 'sft31-packed-full-owner-short-v1-phase-decision.json']],
        'resource_receipt': {'cpu_affinity': sorted(os.sched_getaffinity(0)), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'actual_RSS_HWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'wall_seconds': time.monotonic() - start, 'framework_model_GPU_imports': False},
    }
    with (HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-result-v2.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'status': result['status'], 'failed_original_metrics': len(failures),
                      'receipt': result['resource_receipt']}, allow_nan=False))


if __name__ == '__main__': main()
