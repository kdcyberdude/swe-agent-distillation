"""Original small query600 controller; only worker identity is rerouted."""
from types import FunctionType

old = __import__('baseline32k-small-SFT600-observer-query600-controller-v1')
worker = __import__('baseline32k-small-SFT600-observer-query600-worker-v2')
origin, reader, WORKER = old.origin, old.reader, worker.ENTRY
validate_observer_outputs = FunctionType(old.validate_observer_outputs.__code__,
    dict(old.validate_observer_outputs.__globals__, worker=worker), 'validate_observer_outputs')
main = FunctionType(old.main.__code__, dict(old.main.__globals__, WORKER=WORKER,
    validate_observer_outputs=validate_observer_outputs), 'main')
main.__dict__.update(old.main.__dict__)
if __name__ == '__main__':main()
