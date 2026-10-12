"""Root-only fresh admission; unchanged reserve applies to the actual NVMe output filesystem."""
import argparse
from pathlib import Path
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v4')
prior=__import__('baseline32k-small-sft-native-early-capture-root-v3')

def output_filesystem(w,prep):
    w.require(prep['output_routing']==dict(queue=str(w.OUTPUT_QUEUE),filesystem=str(w.OUTPUT_BASE)),
        'Pinned actual queue and output filesystem')
    w.require(w.OUTPUT_BASE.is_dir() and not w.OUTPUT_BASE.is_symlink()
        and w.OUTPUT_BASE.resolve()==w.OUTPUT_BASE,'Existing direct NVMe output base')
    if w.OUTPUT_QUEUE.exists():
        w.require(w.OUTPUT_QUEUE.is_dir() and not w.OUTPUT_QUEUE.is_symlink()
            and w.OUTPUT_QUEUE.resolve()==w.OUTPUT_QUEUE
            and w.OUTPUT_QUEUE.stat().st_dev==w.OUTPUT_BASE.stat().st_dev,
            'Queue remains on pinned output filesystem')
        status=w.OUTPUT_QUEUE/'status.json'
        if status.exists():
            queue=w.read(status)
            w.require(not queue['paused'] and not queue['running'] and not queue['pending']
                and not queue['orphaned_jobs'],'Fresh NVMe queue is idle and unpaused')
        w.require(not (w.OUTPUT_QUEUE/'PAUSED').exists()
            and not any((w.OUTPUT_QUEUE/'ready').glob('*.json'))
            and not (w.OUTPUT_QUEUE/'jobs'/prep['job_label']).exists(),
            'Fresh unpaused NVMe queue label; no prepared competing jobs')
    return w.OUTPUT_BASE

EDITS=[("assert w.sha(w.PREP) == 'de7c8d13e95e812148af19533391fe1d6a206d3ed5b8510f23d900e1c347f799'",
    "assert w.sha(w.HERE/(w.PREFIX+'PREP-v3.json')) == w.PREDECESSOR_SHA256",1),
    ("    additional = dict(prior['additional_source_sha256'])\n",
     "    additional = dict(prior['additional_source_sha256'])\n    assert additional[str(w.QUEUE_SOURCE)] == w.QUEUE_PREDECESSOR_SHA256\n    additional[str(w.QUEUE_SOURCE)] = w.QUEUE_SOURCE_SHA256\n",1),
    ("w.PREFIX+'CPUproof-v3.json'","w.PREFIX+'CPUproof-v4.json'",1),
    ('shutil.disk_usage(w.ROOT).free','shutil.disk_usage(output_filesystem(w,prep)).free',1),
    ("w.PREFIX+'root-admission-review-v3.json'","w.PREFIX+'root-admission-review-v4.json'",1),
    ("w.PREFIX+'controller-v3.py'","w.PREFIX+'controller-v4.py'",1),
    ("w.PREFIX+'manifest-v3.json'","w.PREFIX+'manifest-v4.json'",1)]
admit=worker.observer.private(prior.admit,None,EDITS,
    globals_override=dict(worker=worker,output_filesystem=output_filesystem,__file__=str(Path(__file__).resolve())))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true')
    print(prior.json.dumps(admit() if parser.parse_args().admit else dict(default_off=True,GPU_calls=0)))
