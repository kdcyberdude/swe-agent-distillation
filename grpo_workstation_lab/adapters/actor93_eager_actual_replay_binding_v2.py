"""Exact V1 actual HTTP/native/head joins rebound to the V2 owner namespace."""
from types import FunctionType
import actor93_eager_actual_replay_binding_v1 as original
for _name, _value in original.__dict__.items():
    if not _name.startswith('__'): globals()[_name] = _value
ARTIFACT = LAB / 'experiments/ACTOR93EAGERDIAGV2'
UNIT = 'grpo-lab-actor93eagerdiagv2.service'
for _name, _value in original.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is original.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('config_path', 'inputs_path', 'output'): parser.add_argument('--'+name.replace('_', '-'), required=True)
    freeze(**vars(parser.parse_args()))
