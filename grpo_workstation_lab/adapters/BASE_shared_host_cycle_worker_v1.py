"""One isolated shared-host update and fresh restore using the original run bodies."""
from BASE_shared_host_cycle_common_v1 import *
import BASE_shared_host_cycle_common_v1 as common
import BASE_cache_matched_cycle_update_worker_v1 as original_update
import BASE_cache_matched_cycle_restore_worker_v1 as original_restore
from types import SimpleNamespace

_SCOPE = None


def tensor_sha(value):
    import torch
    require(value.device.type == 'cpu' and value.is_contiguous(), 'Hash exact existing shared CPU bytes')
    raw = value.detach().view(torch.uint8).reshape(-1); digest = hashlib.sha256()
    for start in range(0, raw.numel(), 16 * 2**20):
        digest.update(raw[start:start + 16 * 2**20].numpy().tobytes())
    return digest.hexdigest()


def require_original_attention(policy):
    configs = [policy.config, *[layer.self_attn.config for layer in policy.text_model.layers]]
    require(len(policy.text_model.layers) == 60 and len(configs) == 61
        and all(config._attn_implementation == PROFILE['attention_backend'] for config in configs),
        'All61 actual original V8 attention configurations required')


@contextmanager
def shared_factory_scope(manifest):
    global _SCOPE
    require(_SCOPE is None, 'One shared-host worker scope required')
    from shared_frozen_native_provider_v1 import ReadonlySharedProvider
    from qat_bf16_recomputed_policy_v25_shared_host_frozen_v1 import setup_shared_host_backing
    key = str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')
    _, ready = common._READY[key]
    provider = ReadonlySharedProvider(check_link(manifest['shared_backing_plan']), ready['fd_links'], ready['owner'])
    observer = shared_backward.PreparedObserver(provider.prepared)
    factory = setup_shared_host_backing(provider.dense, observer, provider)
    dense = check_link(ready['build_receipts']['dense'])['raw_hashes']['tensor_sha256']
    require(set(dense) == set(provider.plan['specs']) and len(dense) == 410, 'Actual all410 creator dense hashes required')
    for name, spec in provider.plan['specs'].items():
        value = provider.dense(name, spec)
        require(tensor_sha(value) == dense[name], 'Exact shared dense bytes differ: ' + name)
        del value
    _SCOPE = {'provider': provider, 'observer': observer, 'factory': factory, 'ready': ready}
    try:
        with original.benchmark.factory25_scope(): yield
    finally:
        try:
            require(observer.profile is None, 'Shared prepared profiler remained active')
        finally:
            try: original.benchmark.storage.native.clear_native_marlin_caches()
            finally: _SCOPE = None
        # Policy/saved tensors retain provider references. Only the coordinator
        # releases backing after all actual reader processes have closed.


def current_factory():
    require(_SCOPE is not None, 'Actual shared provider scope required')
    return _SCOPE['factory']


def load_initial_BASE(manifest, metadata, rank, inputs):
    proxy = SimpleNamespace(**{**learner.__dict__, 'factory': current_factory()})
    result = FunctionType(frozen.load_initial_BASE.__code__,
        {**frozen.load_initial_BASE.__globals__, 'learner': proxy},
        argdefs=frozen.load_initial_BASE.__defaults__)(manifest, metadata, rank, inputs)
    require_original_attention(result[0])
    return result


def actual_memory_gate(inputs):
    owner = _SCOPE['ready']['owner']
    artifact = Path(inputs['cache_owner_expectation']['artifact_root'])
    manifest = controls.read_json(artifact / 'manifest.json')
    admission = controls.read_json(artifact / 'parent_admission_v1.json')
    cgroup = Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]
    proc = Path('/proc') / str(owner['main_pid'])
    start = int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    main_cgroup = (proc / 'cgroup').read_text().strip().partition('0::')[2]
    benchmark.storage.owned_memory_identity(inputs['cache_owner_expectation'], manifest, admission, owner,
        cgroup, os.environ.get('INVOCATION_ID'), controls.digest(artifact / 'manifest.json'), start, main_cgroup)
    directory = Path('/sys/fs/cgroup') / cgroup.lstrip('/')
    peak, maximum = int((directory / 'memory.peak').read_text()), int((directory / 'memory.max').read_text())
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    require(maximum == 192 * 2**30, 'Actual whole-owner192GiB maximum required')
    return {'whole_CPU_cache_memory_eligible': peak <= 160 * 2**30 and available >= 32 * 2**30,
        'actual_whole_owner_peak_bytes': peak, 'actual_cgroup': str(directory),
        'actual_owner_invocation_id': owner['invocation_id'], 'cgroup_memory_max_bytes': maximum,
        'host_MemAvailable_bytes': available, 'shared_backing_already_in_whole_owner_peak': True,
        'no_six_private_whole_cache_allocation': True}


def require_cache_closed(policy=None):
    closed = FunctionType(original.require_cache_closed.__code__, common.__dict__)(policy)
    require(_SCOPE is not None and _SCOPE['observer'].profile is None, 'Provider profiler must close before sole step')
    if policy is not None: require_original_attention(policy)
    return {**closed, 'private_packed_CPU_cache_empty': True, 'prepared_provider_scope_closed_before_step': True,
        'shared_backing_released_before_step': False}


def run_backward(policy, optimizer, inputs, device, directory, pins, arm, manifest):
    require(arm == ARM, 'One actual shared-host candidate arm required')
    require_original_attention(policy)
    result = shared_backward.run_branch(policy, optimizer, inputs, device, directory, pins,
        _SCOPE['observer'], actual_memory_gate)
    import torch
    require(torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled(),
        'Actual strict COMMON backend changed')
    hashes = check_link(_SCOPE['ready']['build_receipts']['packed'])['raw_hashes']['tensor_sha256']
    rows = result['cache_profile']['prepared_buffers']
    require(len(rows) == 240 and set(hashes) == {key + '::' + suffix for key in rows for suffix in ('q', 'scales')}
        and all(row['q_sha256'] == hashes[key + '::q'] and row['scale_sha256'] == hashes[key + '::scales']
            for key, row in rows.items()), 'Actual all240 sealed prepared bytes differ from creator')
    require_cache_closed(policy)
    return {**result, 'control_deterministic_algorithms': True, 'control_deterministic_warn_only': False,
        'attention_config_restored_to_original_V8_before_step': True}


def initial_state(path, manifest, policy, optimizer, device, rank, inputs, output, arm):
    require(arm == ARM, 'Actual shared candidate initialization only')
    return _initial_state(path, manifest, policy, optimizer, device, rank, inputs, output, arm)


def compare_before_step(path, manifest, arm, rank, result, gradients, device, output):
    import torch
    import torch.distributed as dist
    baseline = historical_record(manifest, 'update', rank)
    left = baseline['diagnostic_gradients']
    require(controls.digest(left['path']) == left['sha256'], 'Original observed full144 gradient bytes changed')
    comparison = compare_gradients(left, gradients, device)
    flags = {'losses_exact': result['losses'] == baseline['backward']['losses'],
        'grad_norm_exact': result['grad_norm'] == baseline['backward']['grad_norm'],
        'all240_packed_buffers_exact': result['all240_packed_buffers_match_baseline'],
        'all_original_selected_forward_outputs_exact': result['all_original_call_selected_forward_outputs_exact_equal']}
    gates = torch.tensor([int(value) for value in flags.values()], device=device)
    dist.all_reduce(gates, op=dist.ReduceOp.MIN)
    raw = {**comparison, 'local_objective_flags': flags,
        'all6_objective_flags': dict(zip(flags, map(bool, gates.tolist()))),
        'all6_original_losses_norm_forward_and240_buffers_exact': bool(gates.all().item()),
        'candidate_optimizer_steps_at_comparison': learner._OPTIMIZER_STEPS}
    atomic_new_json(output / f'comparison-before-step-rank{rank}.json', raw)
    require(comparison['all_six_ranks_exact_equal'] and gates.all().item() and learner._OPTIMIZER_STEPS == 0,
        'Candidate full144 mismatch preserved; its optimizer step is refused')
    return raw


def verify_updated_against_historical(manifest, rank, checksum, state, rng):
    baseline = historical_record(manifest, 'update', rank)
    require(checksum == baseline['adapter_sha256'] and state == baseline['optimizer_state']
        and rng == baseline['CPU_CUDA_RNG'], 'Actual sole-step adapter/AdamW/RNG differs from historical baseline')


def verify_restored_against_historical(manifest, rank, checksum, state, rng, scores, segment):
    baseline = historical_record(manifest, 'restore', rank)
    require(checksum == baseline['adapter_sha256'] and state == baseline['optimizer_state']
        and rng == baseline['CPU_CUDA_RNG'] and scores.tolist() == baseline['sampled_action_scores']
        and len(segment.input_ids) == 1561 and len(scores) == 259,
        'Actual fresh6 state/full genuine scores differ from same-rank historical baseline')


def owned_restore_start(path, arm):
    require(arm == ARM, 'One shared-host restore arm required')
    def restore_preflight(actual):
        manifest, _, inputs = preflight(actual)
        _, metadata = validate_diagnostic_export(actual, manifest, arm)
        inputs['_actual_previous_update'] = phase_record(actual, manifest, arm, 'update', int(os.environ['LOCAL_RANK']))
        return manifest, metadata, inputs
    header = FunctionType(common._owned_start.__code__,
        {**common._owned_start.__globals__, 'preflight': restore_preflight},
        argdefs=common._owned_start.__defaults__, closure=common._owned_start.__closure__)
    return common.finish_owned_start(path, header(path))


# Reuse run bodies and the original sole clip/AdamW step. Changes are counted
# at exact source statements; no schedule/loss/VJP/optimizer body is copied.
clip_and_step = original_update.clip_and_step
_initial_tree = ast.parse(inspect.getsource(original_update.initial_state))
_initial_changes = {'arm': 0, 'baseline': 0, 'prior': 0}
for node in ast.walk(_initial_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "arm == 'whole_cpu_cache_short_local_head8'":
        node.left = ast.Constant(True); node.comparators = [ast.Constant(True)]; _initial_changes['arm'] += 1
    elif isinstance(node, ast.Call) and ast.unparse(node) == "phase_record(path, manifest, 'baseline', 'update', rank)":
        node.func = ast.Name(id='historical_record', ctx=ast.Load()); node.args = [ast.Name(id='manifest', ctx=ast.Load()), ast.Constant('update'), ast.Name(id='rank', ctx=ast.Load())]
        _initial_changes['baseline'] += 1
    elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'prior':
        node.value = ast.parse("historical.BASELINE / 'update/initial_state'", mode='eval').body; _initial_changes['prior'] += 1
_initial_tree.body[0].name = '_initial_state'
require(_initial_changes == {'arm': 2, 'baseline': 1, 'prior': 1}, 'Only exact old initial-state handoff boundaries may change')
exec(compile(ast.fix_missing_locations(_initial_tree), __file__, 'exec'), globals())

_changes = {'scope': 0, 'immutable': 0, 'load': 0, 'backward': 0, 'factory': 0, 'summary': 0, 'ready': 0, 'state': 0, 'restore': 0, 'config': 0}
_run_trees = {}


class SharedRun(ast.NodeTransformer):
    def visit_Call(self, node):
        text = ast.unparse(node)
        if text == 'benchmark.factory25_scope()':
            node.func = ast.Name(id='shared_factory_scope', ctx=ast.Load()); node.args = [ast.Name(id='manifest', ctx=ast.Load())]; _changes['scope'] += 1
        elif text == 'frozen.immutable_inputs(manifest)':
            node.func = ast.Name(id='immutable_inputs', ctx=ast.Load()); _changes['immutable'] += 1
        elif text.startswith('frozen.load_initial_BASE('):
            node.func = ast.Name(id='load_initial_BASE', ctx=ast.Load()); _changes['load'] += 1
        elif text.startswith('benchmark.run_branch('):
            node.func = ast.Name(id='run_backward', ctx=ast.Load()); node.args.append(ast.Name(id='manifest', ctx=ast.Load())); _changes['backward'] += 1
        elif text.startswith(('learner.factory.make_policy(', 'learner.factory.init_policy(')):
            node.func.value = ast.Call(func=ast.Name(id='current_factory', ctx=ast.Load()), args=[], keywords=[]); _changes['factory'] += 1
        return self.generic_visit(node)

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        target = ast.unparse(node.targets[0])
        if target == '(policy, _)':
            _changes['config'] += 1
            return [node, *ast.parse('require_original_attention(policy)').body]
        if target == 'gradients':
            _changes['summary'] += 1
            return [node, *ast.parse("atomic_new_json(output / f'backward-before-comparison-rank{rank}.json', {**row, 'backward': result, 'diagnostic_gradients': gradients, 'optimizer_steps': 0, 'cache_closed_before_step': closed})").body]
        if target == 'backward_finished':
            _changes['ready'] += 1
            return [*ast.parse("require(immutable == immutable_inputs(manifest), 'Shared READY/inputs changed before sole step')").body, node]
        if target == 'hashes':
            _changes['state'] += 1
            return [node, *ast.parse('verify_updated_against_historical(manifest, rank, checksum, state, post_rng)').body]
        return node

    def visit_Expr(self, node):
        node = self.generic_visit(node)
        if isinstance(node.value, ast.Call) and ast.unparse(node.value).endswith("'Frozen base sentinels changed during original restore checks')"):
            _changes['restore'] += 1
            return [node, *ast.parse('verify_restored_against_historical(manifest, rank, restored, actual_state, restored_rng, after, segment)').body]
        return node


for source, name in ((original_update.run, '_update'), (original_restore.run, '_restore')):
    tree = ast.parse(inspect.getsource(source)); tree.body[0].name = name
    tree = ast.fix_missing_locations(SharedRun().visit(tree)); _run_trees[name] = tree
    exec(compile(tree, __file__, 'exec'), globals())
require(_changes == {'scope': 2, 'immutable': 4, 'load': 1, 'backward': 1, 'factory': 2,
    'summary': 1, 'ready': 1, 'state': 1, 'restore': 1, 'config': 1}, 'Only exact shared source/storage/state boundaries may change')


def run(path, phase):
    require(phase in ('update', 'restore'), 'One update or fresh restore phase required')
    with common_backend():
        return (_update if phase == 'update' else _restore)(Path(path), ARM)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--phase', choices=('update', 'restore'), required=True)
    args = parser.parse_args(); run(args.manifest, args.phase)
