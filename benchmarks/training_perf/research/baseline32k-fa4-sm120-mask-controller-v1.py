"""Unchanged 100/110/120-second pad32 controller with its actual 2 GiB cache cap."""
from types import FunctionType

worker = __import__("baseline32k-fa4-sm120-mask-worker-v1")
base = __import__("baseline32k-small-sft-fa4-pad32-controller-v2")
WORKER, CACHE_BYTES = worker.ENTRY, base.CACHE_BYTES
root_identity = FunctionType(base.root_identity.__code__, dict(base.root_identity.__globals__, worker=worker), "root_identity")
main = FunctionType(base.main.__code__, dict(base.main.__globals__, worker=worker, WORKER=WORKER,
                                           root_identity=root_identity, __file__=__file__, __doc__=__doc__),
                    "main", base.main.__defaults__, base.main.__closure__)
if __name__ == "__main__":
    main()
