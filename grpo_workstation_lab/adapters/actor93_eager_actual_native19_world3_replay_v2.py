"""Exact frozen native19 V1 replay rebound to V2 evidence and ownership."""
from types import FunctionType
import actor93_eager_actual_native19_world3_replay_v1 as original
import actor93_eager_actual_replay_binding_v2 as binding
for _name, _value in original.__dict__.items():
    if not _name.startswith('__') and _name != 'binding': globals()[_name] = _value
IDENT = 'ACTOR93EAGERACTUALNATIVE19WORLD3V2'
UNIT = 'grpo-lab-actor93eageractualnative19world3v2.service'
for _name, _value in original.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is original.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--manifest', required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
