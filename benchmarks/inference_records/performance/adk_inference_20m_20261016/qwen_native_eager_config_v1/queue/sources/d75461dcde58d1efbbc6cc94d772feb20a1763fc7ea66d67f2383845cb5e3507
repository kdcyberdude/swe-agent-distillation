"""Recheck actual hardware counters in this boot before an expensive ADK run."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3

from inference_adk_profile_probe import run as probe
from gpu_queue import UUIDS


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();spec=json.loads(args.spec.read_text())
    driver=Path(spec['campaign_driver'])
    if hashlib.sha256(driver.read_bytes()).hexdigest()!=spec['campaign_driver_sha256']:
        raise ValueError('Campaign driver changed')
    directory=args.output.parent/'current_boot_counter_admission'
    probe(directory,campaign_collector=True)
    observed=set()
    for path in directory.glob('*.sqlite'):
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as c:
            metadata=dict(c.execute('SELECT id,uuid FROM TARGET_INFO_GPU'))
            for t,count in c.execute('SELECT typeId,count(*) FROM GPU_METRICS GROUP BY typeId'):
                gpu=t&255
                if count<=0 or not 0<=gpu<6 or metadata[gpu].removeprefix('GPU-')!=UUIDS[gpu].removeprefix('GPU-'):
                    raise ValueError('Hardware counters do not match allocated GPUs0–5')
                observed.add(gpu)
    if observed!=set(range(6)):raise ValueError('Missing counter samples from an allocated GPU')
    (directory/'boot_admission.json').write_text(json.dumps(dict(passed=True,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gpus=sorted(observed),
        scope='Current-boot counter access before model startup; full-window coverage remains independently audited.'),indent=2)+'\n')
    runpy.run_path(str(driver),run_name='__main__')
