"""Identical original controller body with the v2 native child route."""
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v2')
prior=__import__('baseline32k-small-sft-native-early-capture-controller-v1')
old,EDITS=prior.old,prior.EDITS
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY))
if __name__=='__main__':main()
