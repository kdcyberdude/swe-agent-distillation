"""HELD thin worker: original full144/state core plus one bounded stream scope."""
import BASE_shared_host_MLP_stream_cycle_common_v1 as _stream_worker_common
import BASE_shared_host_MLP_cycle_worker_v1 as _stream_worker_source
import BASE_shared_host_MLP_stream_attention_caller_v1 as stream_caller

globals().update({name: value for name, value in vars(_stream_worker_source).items() if not name.startswith('__')})
common = _stream_worker_common
for _name, _value in tuple(vars(_stream_worker_source).items()):
    if _name in vars(_stream_worker_source.common) and _value is vars(_stream_worker_source.common)[_name]:
        globals()[_name] = vars(common)[_name]
    elif isinstance(_value, FunctionType) and _value.__globals__ is vars(_stream_worker_source):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
_SCOPE = None
_MLP_branch = FunctionType(_stream_worker_source._cached_branch.__code__, globals())


def _stream_branch(policy, optimizer, inputs, device, directory, pins, observer, memory_gate):
    artifact = Path(inputs['cache_owner_expectation']['artifact_root'])
    qualification = common.stream_runtime_gates(controls.read_json(artifact / 'manifest.json'))
    with stream_caller.attention_scope(policy, device, enabled=True, qualification=qualification) as state:
        result = _MLP_branch(policy, optimizer, inputs, device, directory, pins, observer, memory_gate)
    stream_caller.require_closed()
    require(state['all61_original_configs_restored'] is True, 'Original V8 configs must restore before gradient inspection')
    return {**result, 'actual_four_stream_scope': state, 'stream_scope_closed_before_gradient_inspection': True,
        'stream_scope_closed_before_step': True, 'attention_execution_profile': PROFILE['candidate_attention_backend']}


shared_backward = SimpleNamespace(**{**vars(_stream_worker_source.shared_backward), 'run_branch': _stream_branch})
_scope_generator = FunctionType(_stream_worker_source._scope_generator.__code__, globals(),
    argdefs=_stream_worker_source._scope_generator.__defaults__, closure=_stream_worker_source._scope_generator.__closure__)
shared_factory_scope = contextmanager(_scope_generator)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--phase', choices=('update', 'restore'), required=True)
    args = parser.parse_args(); run(args.manifest, args.phase)
