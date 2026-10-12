"""Original bounded one-child lifecycle; GPU2 active, all six reserved."""
from types import FunctionType
worker = __import__('baseline32k-small-sft-fa2-local32k-worker-v1')
prior = __import__('baseline32k-small-sft-window32k-diagnostic-controller-v2')
WORKER = worker.ENTRY
root_identity = FunctionType(prior.root_identity.__code__,
    dict(prior.root_identity.__globals__, worker=worker), 'root_identity')
base = prior.prior.old.old
main = worker.observer.private(base.main, None,
    [("=={'full256','tail'}", "=={'fa2-local32k'}", 1)],
    globals_override=dict(worker=worker, WORKER=WORKER,
        root_identity=root_identity, __file__=__file__, __doc__=__doc__))
if __name__ == '__main__':
    main()
