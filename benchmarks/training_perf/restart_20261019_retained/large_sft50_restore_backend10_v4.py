"""Keep the original window deadline; let an admitted bounded attempt finish."""
import json,os,signal,time
from pathlib import Path
try:
    from . import large_sft50_restore_backend10_v1 as parent
except ImportError:
    import large_sft50_restore_backend10_v1 as parent
LABEL='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'
D=parent.A.parent/'gpu_queue/jobs'/LABEL
PROC=Path('/proc');ENTRY=str(parent.R/'benchmarks/training_perf/large_sft_fresh_cache33_service_isolated_run.py')


def active_job():
    if not (D/'launch.json').exists():return False
    launch=json.loads((D/'launch.json').read_text());process=PROC/str(launch['pid'])
    if launch['boot_id']!=(PROC/'sys/kernel/random/boot_id').read_text().strip() or not process.exists():return False
    try:args=(process/'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return False
    if ENTRY.encode() not in args or b'--output' not in args:return False
    index=args.index(b'--output')+1
    return index<len(args) and Path(os.fsdecode(args[index])).resolve()==(D/'worker').resolve()


def main():
    parent.LABEL=LABEL;parent.RECEIPT=D/'receipt.json'
    parent.DECISION=parent.A/'cache33_backend10_user_approval_v3.json'
    parent.LOG=parent.A/'cache33_backend10_restoration_v4.jsonl';parent.READY=parent.A/'cache33_backend10_restoration_ready_v4.json'
    parent.authorized();token,row=parent.session();assert row['enabled'] is False and row['status']=='disabled'
    assert not parent.LOG.exists() and not parent.READY.exists()
    prior=parent.A/'cache33_backend10_restoration_ready_v3.json';deadline=json.loads(prior.read_text())['deadline_monotonic']
    def stop(signum,frame):raise SystemExit(signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGHUP,stop)
    with parent.READY.open('x') as file:file.write(json.dumps(dict(PID=os.getpid(),job=LABEL,source_sha256=parent.sha(__file__),
        core_source_sha256=parent.sha(parent.__file__),decision_sha256=parent.sha(parent.DECISION),deadline_monotonic=deadline,
        maximum_active_GPU_extension_seconds=1440,extension_requires_same_boot_exact_live_controller=True,session_tokens_saved=False))+'\n')
    parent.record('armed',backend_id=10,original_deadline_preserved=True,maximum_active_GPU_extension_seconds=1440)
    try:
        while not parent.RECEIPT.exists() and time.monotonic()<deadline:time.sleep(60)
        if not parent.RECEIPT.exists() and active_job():
            # Queue timeout1310s bounds this already admitted GPU controller.
            # A single1440s allowance covers that bound and cleanup; no second job.
            parent.record('bounded_active_GPU_extension',job=LABEL,maximum_seconds=1440)
            extra=time.monotonic()
            while not parent.RECEIPT.exists() and time.monotonic()-extra<1440:time.sleep(60)
        parent.record('GPU_terminal_receipt' if parent.RECEIPT.exists() else 'restoration_deadline',job=LABEL,
            GPU_exit_code=json.loads(parent.RECEIPT.read_text())['exit_code'] if parent.RECEIPT.exists() else None)
    finally:parent.restore()


if __name__=='__main__':main()
