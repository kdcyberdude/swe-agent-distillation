"""Thin shared-cycle entry binding the repaired common namespace before execution."""
import BASE_shared_host_cycle_common_v2 as _common_v2
import BASE_shared_host_cycle_worker_v1 as _previous_worker

globals().update({name: value for name, value in vars(_previous_worker).items()
    if not name.startswith('__')})
common = _common_v2
for _name, _value in tuple(vars(_previous_worker).items()):
    if _name in vars(_previous_worker.common) and _value is vars(_previous_worker.common)[_name]:
        globals()[_name] = vars(common)[_name]
    elif isinstance(_value, FunctionType) and _value.__globals__ is vars(_previous_worker):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

# contextmanager's wrapper belongs to contextlib; rebind its actual generator
# explicitly so loader, profiler and cleanup all see this one _SCOPE.
_scope_generator = FunctionType(_previous_worker.shared_factory_scope.__wrapped__.__code__,
    globals(), argdefs=_previous_worker.shared_factory_scope.__wrapped__.__defaults__,
    closure=_previous_worker.shared_factory_scope.__wrapped__.__closure__)
shared_factory_scope = contextmanager(_scope_generator)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--phase', choices=('update', 'restore'), required=True)
    args = parser.parse_args(); run(args.manifest, args.phase)
