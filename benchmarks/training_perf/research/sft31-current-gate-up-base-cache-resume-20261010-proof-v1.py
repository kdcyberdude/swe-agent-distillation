"""Bounded actual source-composition proof; reuse retained checks, no tensor stand-ins."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'
MOUNT = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
ROOT = HERE.parents[2]
META = {
    HERE / (MOUNT + 'prepare-integration-v2.json'),
    HERE / 'sft31-current-MLP-base-output-cache-resume-20261010-proof-v1.json',
    HERE / 'sft31-current-raw-q59-localization-resume-20261010-common-input-VJP-root-closed-fixture-review-v2.json',
}
bytes_read, reads = 0, {}


def audit(event, args):
    global bytes_read
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(args[0]).resolve()
    if not path.is_relative_to(ROOT):
        return
    mode = args[1]
    if mode is not None and any(char in mode for char in 'wa+'):
        if path == HERE / (PREFIX + 'proof-v1.json'):
            return
        raise ValueError('Source proof forbids other writes')
    if not path.is_file():
        return
    if path.suffix != '.py' and path not in META:
        raise ValueError('Source proof forbids payload/reference/trace/other metadata: ' + str(path))
    size = path.stat().st_size
    bytes_read += size
    if bytes_read > 32 * 1024**2:
        raise ValueError('Source/metadata32MiB read cap')
    reads[str(path)] = reads.get(str(path), 0) + 1


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def render(source):
    ast.parse(source)
    compile(source, '<source_only_no_execution>', 'exec')
    return dict(bytes=len(source.encode()), sha256=hashlib.sha256(source.encode()).hexdigest())


def function(source, name):
    selected = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(selected) == 1
    return ast.dump(selected[0], include_attributes=False)


def main():
    started = time.perf_counter()
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    assert not __import__('os').environ.get('CUDA_VISIBLE_DEVICES')
    assert __import__('os').sched_getaffinity(0) == {44}
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(HERE / (PREFIX + 'NEVER_CREATED_PYC'))
    sys.addaudithook(audit)
    binding = load(HERE / (PREFIX + 'binding-v1.py'), 'actual_new_cache_source_composition')
    prototype = json.loads((HERE / 'sft31-current-MLP-base-output-cache-resume-20261010-proof-v1.json').read_text())
    fixture = json.loads((HERE / 'sft31-current-raw-q59-localization-resume-20261010-common-input-VJP-root-closed-fixture-review-v2.json').read_text())
    plan = json.loads((HERE / (MOUNT + 'prepare-integration-v2.json')).read_text())
    protected = json.dumps(plan, sort_keys=True)
    route = binding.build_route(plan, None)
    seams = load(HERE / 'sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py', 'exact_source_inverse')
    current = load(binding.CURRENT, 'actual_frozen_mount_comparison')
    ancestor = current.build_route(plan, None)
    selected = Path(plan['selected_worker_snapshot']).read_text()
    original_tensor = ancestor.route.training_source(selected, 'candidate')
    tensor = route.namespace['training_source'](selected, 'candidate')
    outer_input = inspect.getsource(route.namespace['original'].run)
    outer = route.namespace['raw_outer_source'](outer_input)
    worker_input = (HERE / 'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py').read_text()
    main_node = next(n for n in ast.parse(worker_input).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    main_input = ast.get_source_segment(worker_input, main_node)
    main_source = route.namespace['route_main_source'](main_input)
    mlp = load(HERE / 'sft31-current-sharded-MLP-replay-resume-20261010-candidate-v1.py', 'actual_original_MLP_bypass')
    mlp_original = mlp.forward_source(mlp.ORIGINAL.read_text())
    mlp_changed = binding.mlp_forward_source(mlp_original, seams.change)
    owner = binding.OWNER.read_text()
    owner_changed = binding.candidate.owner_source(owner)
    tensor_inverse = tensor.replace(
        '                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n', '', 1).replace(
        '                _gate_up_cache_terminal(repetition, batch_index)\n', '', 1)
    gates = dict(
        retained31_checks_pinned_and_reused=prototype['passed'] and prototype['checks_count'] == 31 and all(prototype['checks'].values()),
        common_fixture_review_referenced_no_payload_read=fixture['actual_CUDA_fixture_eligible'] and all(fixture['gates'].values()),
        original_owner_entire_backward_AST_unchanged=function(owner, 'backward') == function(owner_changed, 'backward'),
        entire_owner_source_inverse=owner_changed.replace('return owner._mlp_base_output_cache.get(inputs, spec)', 'return native._native_forward(inputs, spec)', 1) == owner,
        actual_continuous_tensor_source_inverse=tensor_inverse == original_tensor,
        original_loss_gradient_optimizer_contract_preserved=tensor_inverse == original_tensor,
        actual_post_factory_namespace_callbacks_bound=route.namespace['_gate_up_cache_marker'] is route.cache_callbacks['_gate_up_cache_marker'] and route.namespace['_gate_up_cache_terminal'] is route.cache_callbacks['_gate_up_cache_terminal'],
        actual_private_factory_uses_new_protocol=route.binding.make_scope_module.__globals__['LayerProtocol'] is route.cache_protocol,
        actual_private_MLP_installation_uses_chunk_inverse='_gate_up_forward_source' in route.mlp.installation.__globals__ and '_gate_up_forward_source(candidate.forward_source(source), _gate_up_change)' in inspect.getsource(route.mlp.installation),
        preserved_chunk1024_original_MLP_arithmetic='enumerate(inputs.split(TOKEN_CHUNK, dim=-2))' in mlp_changed and 'value = self._original_forward(self, part)' in mlp_changed and 'pieces.append(value)' in mlp_changed and 'torch.cat(pieces, dim=-2)' in mlp_changed,
        both_rendered_outer_main_bind_new_callbacks=all('_gate_up_cache_terminal=_gate_up_cache_terminal' in s and '_gate_up_cache_marker=_gate_up_cache_marker' in s for s in (outer, main_source)),
        exact_cache_memory_arithmetic=binding.candidate.MAX_INPUT_BYTES == 60 * 1952 * 5376 * 2 and binding.candidate.MAX_OUTPUT_BYTES == 60 * 1952 * 21504 * 2 * 2 and binding.candidate.MAX_BYTES == 11333468160,
        mount_and_original_workload_plan_unmodified=json.dumps(plan, sort_keys=True) == protected,
        current_plan_held=plan['default_off'] is True and plan['dispatch_allowed'] is False,
    )
    try:
        route.run('candidate', None)
    except ValueError as error:
        gates['no_runnable_worker_or_dispatch_in_preparation'] = 'distinct reviewed root worker/AP/MF' in str(error)
    else:
        gates['no_runnable_worker_or_dispatch_in_preparation'] = False
    try:
        binding.candidate.GateUpBaseCache(None, (), None, roles=binding.candidate.ROLES)
    except ValueError as error:
        gates['actual_default_off_constructor_rejects_before_framework'] = 'Default-off' in str(error)
    else:
        gates['actual_default_off_constructor_rejects_before_framework'] = False
    gates['no_framework_imports'] = not any(n.split('.')[0] in ('torch', 'triton', 'numpy', 'safetensors') for n in sys.modules)
    pins = {name: ref(Path(name)) for name in sorted(reads)}
    result = dict(schema='gate_up_base_cache_actual_source_preparation_proof_v1', passed=all(gates.values()),
        gates=gates, checks_count=len(gates), completed_utc=datetime.now(timezone.utc).isoformat(),
        source_only=True, default_off=True, dispatch_allowed=False, implementation_mirror_tests=0,
        retained_checks_reexecuted=0, retained_source_checks=31, framework_imports=0, GPU_calls=0,
        tensor_checkpoint_reference_trace_payload_reads=0, queue_calls=0, actual_admission_executed=False,
        actual_replay_equality_executed=False, actual_autograd_executed=False, actual_CUDA_join_cleanup_executed=False,
        retained_prototype_ref=ref(HERE / 'sft31-current-MLP-base-output-cache-resume-20261010-proof-v1.json'),
        common_fixture_ref=ref(HERE / 'sft31-current-raw-q59-localization-resume-20261010-common-input-VJP-root-closed-fixture-review-v2.json'),
        rendered=dict(tensor=render(tensor), outer=render(outer), main=render(main_source), MLP_forward=render(mlp_changed), owner=render(owner_changed)),
        read_pins=pins, source_metadata_bytes_read=bytes_read,
        wall_seconds=time.perf_counter() - started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        qualification={name: False for name in ('numerical', 'training_quality', 'performance', 'fit', 'sustained_MFU', 'time_to_equivalent_quality')},
        remaining_holds=['Ancestor mount V2 actual pre-training failure: helper-loader scope missing storage_guard; repaired-route successor required',
            'Independent new source review and distinct root worker/AP/MF',
            'Actual original-input equality and replay/autograd/cleanup on represented inputs',
            'Actual CUDA fit with per-card clone/transient/allocator reserve',
            'Measured native MLP removable critical time and equality/clone/terminal join cost'])
    assert result['passed'], result['gates']
    (HERE / (PREFIX + 'proof-v1.json')).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'checks_count', 'source_metadata_bytes_read', 'wall_seconds', 'peak_RSS_KiB')}))


if __name__ == '__main__':
    main()
