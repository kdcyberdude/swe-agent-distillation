"""Read the closed V281 native log without changing its owner or permissions."""
import hashlib
import json
from pathlib import Path
import resource
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'mtp4_uni_w480_m120_v281'


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    manifest = json.loads((PREP/'job.json').read_text())
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt = json.loads((job/'receipt.json').read_text())
    measurement = json.loads((job/'worker/measurement.json').read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and not measurement['step_work']['valid']
    run = Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    record = BASE/'runs_mtp4_uni_v281'/run.name
    config = json.loads((record/'server_config.json').read_text())
    source = run/'tmp'/Path(config['native_server_log_path']).name
    before = source.stat()
    command = ['docker','run','--rm','--pull=never','--network=none','--read-only',
        '--cap-drop=ALL','--user=0:0','--cpus=1','--memory=128m','--pids-limit=32',
        '--mount',f'type=bind,src={source},dst=/native,readonly',
        '--entrypoint=/usr/bin/sha256sum',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','/native']
    expected = subprocess.check_output(command,text=True,timeout=30).split()[0]
    helper = runpy.run_path(str(HERE/'close_native_screens_v240.py'))
    target = record/'vllm_native_recovered.log'
    helper['copy_sample'](source,target,expected)
    after = source.stat()
    fields = ('st_ino','st_mtime_ns','st_size','st_uid','st_gid','st_mode')
    assert all(getattr(before,k) == getattr(after,k) for k in fields)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
    with (record/'native_log_recovery.json').open('x') as stream:
        stream.write(json.dumps(dict(source=str(source),bytes=before.st_size,sha256=expected,
            original_metadata_preserved={k:getattr(before,k) for k in fields},
            method='Existing read-only Docker exporter; no GPU, chmod, chown or original-byte changes.'),indent=2)+'\n')
    lines = target.read_text().splitlines()
    terms = ('preempt', 'GPU KV cache size', 'Maximum concurrency', 'Available KV cache memory')
    selected = [line for line in lines if any(term in line for term in terms)]
    report = dict(original_step_work_valid=False,performance_claim_qualified=False,
        native_log_sha256=expected,native_log_bytes=before.st_size,lines=selected,
        scope='Static readout of an already terminal native log. Preemption/capacity messages are diagnostic; no causal speedup, qualified useful MFU or task accuracy claim.')
    with (PREP/'native_preemption_readout_v290.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
