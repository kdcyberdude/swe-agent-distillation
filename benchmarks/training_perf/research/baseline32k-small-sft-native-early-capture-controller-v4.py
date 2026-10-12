"""Frozen native controller, with an exact pinned NVMe output path."""
from pathlib import Path
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v4')
prior=__import__('baseline32k-small-sft-native-early-capture-controller-v3')
old=prior.old

def output_route(plan,output):
    expected=worker.OUTPUT_QUEUE/'jobs'/plan['job_label']/'worker'
    worker.require(plan['output_routing']==dict(queue=str(worker.OUTPUT_QUEUE),filesystem=str(worker.OUTPUT_BASE))
        and Path(output).is_absolute() and Path(output).resolve()==expected,
        'Exact pinned NVMe queue-owned output; no alternate filesystem')
    return Path(output).resolve()

EDITS=[*prior.EDITS,('    output = args.output.resolve()\n',
    '    output = output_route(plan,args.output)\n',1)]
main=worker.observer.private(old.main,None,EDITS,globals_override=dict(WORKER=worker.ENTRY,output_route=output_route))
if __name__=='__main__':main()
