"""ID2 original factory fresh namespace; frozen V1 restore logic unchanged."""
from types import FunctionType
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as __prior_namespace

globals().update({name: value for name, value in vars(__prior_namespace).items() if not name.startswith('__')})
__fresh_original = vars(__prior_namespace)['__fresh_original']
import native_CURRENT_assigned_six_preparation_runtime_v2 as current
RESTORE_PACKET = current.ASSIGNED_PACKET
SOURCE_RECORD = current.PACKET
for _name, _value in vars(__prior_namespace).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__prior_namespace):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
