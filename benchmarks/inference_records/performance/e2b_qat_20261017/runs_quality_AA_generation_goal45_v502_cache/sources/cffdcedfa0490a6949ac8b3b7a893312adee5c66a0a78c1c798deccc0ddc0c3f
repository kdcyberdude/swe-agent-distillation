"""Bracket a whole evaluation controller with native six-board energy counters."""
import hashlib
import json
import math
from pathlib import Path
import time

from energy import BoardEnergy
from gpu_queue import UUIDS


def bounds(samples, start, end, uuids):
    if list(uuids)!=UUIDS or len(samples)!=4 or end<=start:
        raise ValueError('Require four ordered samples and the exact six-board allocation')
    if not (samples[0]['after']<=start<=samples[1]['before']<=samples[1]['after']
            <=samples[2]['before']<=samples[2]['after']<=end<=samples[3]['before']):
        raise ValueError('Energy snapshots do not bracket the controller interval')
    per_gpu={}
    for uuid in uuids:
        values=[s['snapshot']['millijoules'][uuid] for s in samples]
        valid=all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values)
        valid=valid and all(a<=b for a,b in zip(values,values[1:]))
        per_gpu[uuid]=dict(valid=valid,
            lower_joules=(values[2]-values[1])/1000 if valid else None,
            upper_joules=(values[3]-values[0])/1000 if valid else None)
    valid=all(r['valid'] for r in per_gpu.values())
    lo=sum(r['lower_joules'] for r in per_gpu.values()) if valid else None
    hi=sum(r['upper_joules'] for r in per_gpu.values()) if valid else None
    return dict(valid=valid,seconds=end-start,per_gpu=per_gpu,
        lower_joules=lo,upper_joules=hi,
        mean_board_watts_lower=lo/(end-start) if valid else None,
        mean_board_watts_upper=hi/(end-start) if valid else None,
        scope='Whole controller interval enclosing the complete child evaluation process, including '
              'input validation, setup, serving, generation, host grading, cleanup and record export. '
              'Inner counter snapshots bound energy below; outer snapshots bound it above. Selected six '
              'boards include idle/waits; host energy, queue waiting and parent imports are excluded. '
              'Counter resets/unsupported readings remain invalid. No sampling extrapolation or quality claim.')


def measure(call, directory, uuids, *, meter=None):
    if list(uuids)!=UUIDS:raise ValueError('Energy observer excludes physicalGPU6 and unrelated cards')
    directory.mkdir(exist_ok=False)
    if meter is None:meter=BoardEnergy(uuids)
    samples=[]
    def snapshot():
        before=time.perf_counter();value=meter.snapshot();after=time.perf_counter()
        row=dict(before=before,after=after,snapshot=value)
        samples.append(row)
        with (directory/'counter_samples.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
    snapshot();start=time.perf_counter();snapshot()
    error=None
    try:
        return call()
    except BaseException as exception:
        error=type(exception).__name__
        raise
    finally:
        snapshot();end=time.perf_counter();snapshot()
        result=bounds(samples,start,end,uuids)
        result.update(controller_completed=error is None,error_type=error,
            start_monotonic=start,end_monotonic=end,samples=samples,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (directory/'energy.json').write_text(json.dumps(result,indent=2)+'\n')
