"""Default-off identity retry; the original small query600 body is unchanged."""
import argparse
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

old = __import__('baseline32k-small-SFT600-observer-query600-worker-v1')
HERE, ROOT = old.HERE, old.ROOT
ENTRY = Path(__file__).resolve()
PREP = HERE/'baseline32k-small-SFT600-observer-query600-PREP-v2.json'
AP = HERE/'baseline32k-small-SFT600-observer-query600-admitted-v2.json'
require, read, write, sha = old.require, old.read, old.write, old.sha
origin, query, common = old.origin, old.query, old.common
NATIVE, STAGE, OBSERVER = old.NATIVE, old.STAGE, old.OBSERVER
Bridge, bind_native = old.Bridge, old.bind_native

guard_namespace = dict(vars(origin.guard), ENTRY=ENTRY, PREP=PREP, AP=AP)
for name, value in vars(origin.guard).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(origin.guard):
        function = FunctionType(value.__code__, guard_namespace, name, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; guard_namespace[name] = function
guard = SimpleNamespace(**guard_namespace)
namespace = dict(old.namespace, ENTRY=ENTRY, PREP=PREP, AP=AP, guard=guard)
admission = FunctionType(old.admission.__code__, namespace, 'admission')
queue_sources = FunctionType(old.queue_sources.__code__, namespace, 'queue_sources')
run = FunctionType(old.run.__code__, dict(old.run.__globals__, namespace=namespace), 'run')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:run(admission(args.plan), args.output)
    else:print(json.dumps(dict(default_off=True, GPU_calls=0, framework_imports=0, AP_or_dispatch=False)))
