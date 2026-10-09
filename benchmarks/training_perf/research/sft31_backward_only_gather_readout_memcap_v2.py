"""Bind the unchanged component reader to the actual queued plan argument."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import runpy
import time

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    import torch
    torch.set_num_threads(2)
    reader = Path(__file__).with_name('sft31_backward_only_gather_readout_v1.py')
    namespace = runpy.run_path(str(reader))
    job = json.loads((args.job / 'job.json').read_text())
    assert job['command'].count('--plan') == 1
    plan = Path(job['command'][job['command'].index('--plan') + 1])
    assert str(plan) in job['source_sha256']
    globals_ = namespace['verify'].__globals__
    globals_['PLAN'], globals_['torch'] = plan, torch
    try:
        report = namespace['verify'](args.job.resolve())
    except Exception as error:
        report = {'status': 'readout verification failed', 'error_type': type(error).__name__,
                  'error': str(error), 'job': str(args.job.resolve())}
    report.update(prepared_utc=datetime.now(timezone.utc).isoformat(),
                  readout_source_sha256=namespace['sha'](reader),
                  invocation_source_sha256=namespace['sha'](__file__),
                  selected_plan_from_queued_command=str(plan),
                  cpu_seconds=time.monotonic() - globals_['BEGAN'],
                  peak_readout_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  cuda_initialized=torch.cuda.is_initialized())
    namespace['bounded'](); assert not report['cuda_initialized']
    with args.output.open('x') as stream: json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('status', 'cpu_seconds', 'peak_readout_rss_bytes')}))
    raise SystemExit(2 if report['status'] == 'readout verification failed' else 0)
