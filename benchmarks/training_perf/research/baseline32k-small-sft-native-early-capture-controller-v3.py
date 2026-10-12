"""Identical v2 controller body/predicates, with the fresh v3 child route."""
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v3')
prior=__import__('baseline32k-small-sft-native-early-capture-controller-v2')
old,EDITS=prior.old,prior.EDITS
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY))
if __name__=='__main__':main()
