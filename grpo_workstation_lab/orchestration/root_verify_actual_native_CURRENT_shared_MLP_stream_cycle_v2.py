"""Retain all closed-pair numerical gates; bind only FAST2's new closure sources."""
from types import FunctionType, SimpleNamespace
import root_verify_actual_native_CURRENT_shared_MLP_stream_cycle_v1 as _reader_source_v2

globals().update({name: value for name, value in vars(_reader_source_v2).items() if not name.startswith('__')})
for _name, _value in vars(_reader_source_v2).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_reader_source_v2):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound

_candidate_close = {'path': str(LAB / 'orchestration/root_close_native_CURRENT_shared_MLP_stream_cycle_v2.py'),
    'sha256': 'c39692c12febcb50d24b5c8e8266d2d9c7bf84efd6930d7fd97bc8ba9aa234a3'}
_candidate_fresh = {'path': str(LAB / 'orchestration/root_close_native_CURRENT_original_factory_fresh_v3.py'),
    'sha256': 'ba76d634a17d8087b52985e595868978cc2bf7aa19e69c9a83e8b8ddc420e28b'}
_original_load_arm = load_arm


def load_arm(spec, arm, packet):
    require(arm in ('baseline', 'candidate'), 'Only the two original controlled arms are admitted')
    if arm == 'baseline':
        return _original_load_arm(spec, arm, packet)
    routes = {'root_close_native_CURRENT_shared_MLP_stream_cycle_v1': 'root_close_native_CURRENT_shared_MLP_stream_cycle_v2',
        'root_close_native_CURRENT_original_factory_fresh_v2': 'root_close_native_CURRENT_original_factory_fresh_v3'}
    def import_bound(name):
        return _reader_source_v2.importlib.import_module(routes.get(name, name))
    namespace = {**_original_load_arm.__globals__, 'CLOSE_HELPER': _candidate_close,
        'FRESH_HELPER': _candidate_fresh, 'importlib': SimpleNamespace(import_module=import_bound)}
    return FunctionType(_original_load_arm.__code__, namespace,
        argdefs=_original_load_arm.__defaults__)(spec, arm, packet)


if __name__ == '__main__': main()
