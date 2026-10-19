"""Wait for actual NVML samples beyond a completed work interval; no extrapolation."""
import csv
import io
import time


def wait_for_board_tail(path,end,uuids,*,timeout=3,clock=time.monotonic,sleep=time.sleep):
    deadline=clock()+timeout
    while True:
        text=path.read_text();complete=text[:text.rfind('\n')+1];latest={}
        for row in csv.DictReader(io.StringIO(complete)):
            if row['uuid'] in uuids:latest[row['uuid']]=float(row['monotonic_seconds'])
        if set(latest)==set(uuids) and min(latest.values())>=end:
            return dict(work_end_monotonic=end,last_sample_monotonic_per_uuid=latest,all_devices_bracketed=True)
        if clock()>=deadline:raise TimeoutError('Missing actual post-work board samples; do not extrapolate energy')
        sleep(.05)
