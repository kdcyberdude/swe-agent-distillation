"""V6 mathematics with an explicitly qualified short packed-CPU storage profile."""
import copy
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace

import resum_grpo_training_native_value_v6 as _legacy_profile_source
for name, value in _legacy_profile_source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _legacy_profile_source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _legacy_profile_source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound

import native_V6_short_CPU_cache_source_compatibility_v1 as profile
import qat_actor_native_marlin_linear_v4 as packed
import qat_actor_native_marlin_linear_v1 as whole
from short_local_head8_six_call_comparison_v1 import attention_scope

SOURCE_RECORD = profile.PACKET
_BASE_CONTRACT = {**_BASE_CONTRACT, **profile.CONTRACT_DELTA}
CONTRACT = dict(_BASE_CONTRACT)
_PROFILE_SCOPE = None
_legacy_update_core = update
_legacy_runtime_core = runtime_contract
_legacy_guarded_step_core = guarded_optimizer_step
_legacy_configure_core = configure_policy_factory


def configure_policy_factory(name):
    global factory
    native.require(name == 'qat_bf16_recomputed_policy_v25', 'This exact profile retains original factory25 only')
    _legacy_configure_core(name)
    if _PROFILE_SCOPE is not None:
        state = _PROFILE_SCOPE
        state['original_factory'] = factory
        original_init = factory.init_policy

        def init_policy(*args, **kwargs):
            result = original_init(*args, **kwargs)
            native.require(state['attention_context'] is None, 'Only original one policy initialization is permitted')
            context = attention_scope(result[0], 'short_local_head8')
            context.__enter__()
            state['attention_context'] = context
            return result

        factory = SimpleNamespace(**{**factory.__dict__, 'init_policy': init_policy})


def selection(args):
    records = plain_json.loads(args.rollouts.read_text())
    maximum = max(len(row['input_ids']) for item in records for row in item['segments'])
    actions = max(sum(row['action_mask']) for item in records for row in item['segments'])
    spec = getattr(args, 'cache_qualification', None)
    actual_policy = {'version': args.policy_version, 'checkpoint': records[0]['policy_checkpoint']}
    eligible = maximum <= profile.MAX_COMBINED and actions <= profile.MAX_ACTIONS and spec is not None
    if eligible:
        eligible = profile.qualified_state_available(spec,actual_policy)
    qualified = profile.qualification_gate(spec) if eligible else None
    if eligible:
        native.require(maximum <= qualified['maximum_combined_tokens'] and actions <= qualified['maximum_action_tokens'],
            'Actual group exceeds the earned cache geometry envelope')
    return {'profile': profile.PROFILE, 'whole_CPU_cache_enabled': eligible,
        'short_local_head8_enabled': eligible,
        'effective_attention_backend': 'gemma_short_local_head8_attention_v1' if eligible else 'gemma_tiled_efficient_training_v8',
        'maximum_combined_tokens': maximum, 'maximum_action_tokens': actions,
        'effective_CPU_cache_limit_bytes': profile.FULL_CPU_BYTES if eligible else profile.ORIGINAL_CPU_BYTES,
        'effective_CPU_cache_scope': 'whole_checkpoint_until_before_sole_step' if eligible else 'one_current_layer',
        'strict_COMMON_deterministic_algorithms': eligible, 'strict_COMMON_warn_only': False,
        'CUBLAS_WORKSPACE_CONFIG': ':4096:8' if eligible else None,
        'actual_cache_qualification': spec if eligible else None}


def runtime_contract(args):
    return {**_legacy_runtime_core(args), 'native_storage_selection': selection(args)}


def verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256):
    metadata = plain_json.loads((path / 'training_state.json').read_text())
    if metadata.get('source_sha256') == profile.source_pins() and metadata.get('contract') == CONTRACT:
        if _RESUME_COMPATIBILITY is not None: raise ValueError('Legacy compatibility cannot apply to this storage profile')
        profile.verify_profile_completion(path, metadata)
        return _same_contract_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)
    if _RESUME_COMPATIBILITY is None: raise ValueError('Immutable legacy checkpoint requires explicit profile compatibility')
    profile.verify_compatibility(_RESUME_COMPATIBILITY, path, CONTRACT)
    return profile.legacy_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)


def strict_mode():
    native.require(torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
        'Actual unchanged strict COMMON mode required throughout cached backward')


@contextmanager
def storage_scope(args, selected):
    """Only packed storage changes; selector, preparation, forward and VJP stay original."""
    global _PROFILE_SCOPE
    native.require(_PROFILE_SCOPE is None, 'Overlapping storage scopes forbidden')
    if not selected['whole_CPU_cache_enabled']:
        # In particular32768 does not clear caches, replace functions or alter flags.
        yield None
        return
    strict_mode()
    state = {'released': False, 'activated': False, 'selection': selected,
        'attention_context': None, 'original_factory': None,
        'original_layer': packed._current_layer, 'original_limit': packed.CPU_LIMIT_BYTES,
        'original_readout': packed.cache_readout, 'final_readout': None}
    _PROFILE_SCOPE = state
    whole_layer = FunctionType(whole._current_layer.__code__, packed.__dict__)

    def retained_layer(device, layer):
        strict_mode()
        if not state['activated']:
            # The exact selector/init has already completed with its original limit.
            profile.actual_memory_gate(args, selected, before_cache=True)
            packed.clear_native_marlin_caches()
            packed.CPU_LIMIT_BYTES = profile.FULL_CPU_BYTES
            state['activated'] = True
        return whole_layer(device, layer)

    def truthful_readout():
        return {**state['original_readout'](), 'CPU_cache_scope':
            'whole_checkpoint_until_before_sole_step' if state['activated'] else 'one_current_layer',
            'native_storage_profile': profile.PROFILE}

    packed._current_layer, packed.cache_readout = retained_layer, truthful_readout
    try:
        yield state
    finally:
        release_cache()
        _PROFILE_SCOPE = None


def release_cache():
    global factory
    state = _PROFILE_SCOPE
    if state is None or state['released']: return
    state['final_readout'] = packed.cache_readout()
    if state['attention_context'] is not None:
        state['attention_context'].__exit__(None, None, None)
        state['attention_context'] = None
    if state['original_factory'] is not None: factory = state['original_factory']
    if state['activated']: packed.clear_native_marlin_caches()
    packed._current_layer, packed.CPU_LIMIT_BYTES = state['original_layer'], state['original_limit']
    packed.cache_readout = state['original_readout']
    state['released'] = True


def guarded_optimizer_step(policy, optimizer):
    if _PROFILE_SCOPE is not None:
        strict_mode()
        release_cache()  # Packed bytes have no purpose in AdamW/export/reload.
        profile.actual_memory_gate(_PROFILE_ARGS, _PROFILE_SCOPE['selection'], before_cache=False)
    return _legacy_guarded_step_core(policy, optimizer)


def update(args):
    global _PROFILE_ARGS
    _PROFILE_ARGS = args
    selected = selection(args)
    if selected['whole_CPU_cache_enabled']:
        native.require(not torch.cuda.is_initialized(), 'Set strict COMMON before any CUDA initialization')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True, warn_only=False)
    elif (torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
        or os.environ.get('CUBLAS_WORKSPACE_CONFIG') is not None):
        raise ValueError('Original fallback requires its original non-deterministic flag mode')
    with storage_scope(args, selected) as state:
        result = _legacy_update_core(args)
    if not args.preflight and args.output.exists() and not args.backward_only:
        memory = profile.actual_memory_gate(args, selected, before_cache=False)
        rank = int(os.environ['LOCAL_RANK'])
        path = args.output.parent / ('short_CPU_cache_profile_rank%d_completion_v1.json' % rank)
        receipt = {'kind': 'V6_short_CPU_cache_profile_rank_completion_v1', 'status': 'pass', 'rank': rank,
            'current_boot_id': profile.current_boot(), 'invocation_id': os.environ['INVOCATION_ID'],
            'runtime_contract': runtime_contract(args), 'source_sha256': profile.source_pins(),
            'training_state_sha256': old.file_sha256(args.output / 'training_state.json'),
            'actual_memory': memory, 'selection': selected,
            'cache_released_before_sole_step': state is None or state['released'],
            'final_cache_readout': None if state is None else state['final_readout']}
        with path.open('x') as stream: plain_json.dump(receipt, stream, indent=2); stream.write('\n')
    return result


_profile_cli_tree = copy.deepcopy(_tree)
_profile_cli_additions = 0
for index, node in enumerate(_profile_cli_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('args = parser.parse_args('):
        _profile_cli_tree.body[0].body[index:index] = ast.parse("parser.add_argument('--cache-qualification', type=Path)\nparser.add_argument('--cache-qualification-sha')").body
        _profile_cli_tree.body[0].body[index+3:index+3] = ast.parse("if (args.cache_qualification is None) != (args.cache_qualification_sha is None):\n    parser.error('Exact qualification path and SHA must be paired')\nargs.cache_qualification = None if args.cache_qualification is None else {'path': str(args.cache_qualification.resolve()), 'sha256': args.cache_qualification_sha}").body
        _profile_cli_additions += 1
        break
native.require(_profile_cli_additions == 1, 'Exact original V6 CLI boundary required')
exec(compile(ast.fix_missing_locations(_profile_cli_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
