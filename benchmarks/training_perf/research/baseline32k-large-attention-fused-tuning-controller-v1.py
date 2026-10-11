"""Original all6 seven-FD controller, only the launch-tuning worker route."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
worker = load('tuning_controller_worker', 'baseline32k-large-attention-fused-tuning-worker-v1.py')
old = load('tuning_frozen_controller2', 'baseline32k-large-attention-fused-op-numerical-controller-v2.py')
WORKER = worker.ENTRY
scope = dict(old.main.__globals__, worker=worker, WORKER=WORKER, __file__=__file__, __doc__=__doc__)
scope['root_identity'] = FunctionType(old.root_identity.__code__, dict(old.root_identity.__globals__, worker=worker), 'root_identity')
main = FunctionType(old.main.__code__, scope, 'main', old.main.__defaults__)
if __name__ == '__main__': main()
