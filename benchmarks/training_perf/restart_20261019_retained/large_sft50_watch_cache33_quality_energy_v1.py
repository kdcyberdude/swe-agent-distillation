"""Quiet cumulative-energy upper brackets for the exact two future quality jobs."""
import hashlib,json,os,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
sys.path.insert(0,str(R))
from benchmarks.training_perf import large_sft_whole_job_energy as whole
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    began=time.monotonic();boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    archive=A/'research_sources'/Path(__file__).name
    with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
    write(A/'cache33_quality_energy_watcher_start_v1.json',dict(PID=os.getpid(),source=ref(archive),boot_id=boot,poll_seconds=60,
        bound_seconds=21600,GPU_compute=False,physical_GPU6_access=False,session_tokens_saved=False))
    for stage in ('native','eval'):
        label=f'large-sft50-cache33-'+('native-long-quality' if stage=='native' else 'long-eval')+'-seed7-20261020-v1'
        directory=Q/label;receipt=directory/'receipt.json'
        while not receipt.exists():
            assert time.monotonic()-began<21600,'Inspect existing quality chain; no GPU repeat'
            terminal=A/'cache33_quality_chain_seed7_terminal_v1.json'
            if terminal.exists() and not read(terminal)['complete']:
                write(A/'cache33_quality_energy_not_admitted_v1.json',dict(stage=stage,chain_terminal=ref(terminal),no_additional_GPU_work=True));return
            time.sleep(60)
        result=read(receipt)
        if result['exit_code']!=0:
            write(A/f'cache33_{stage}_long_seed7_energy_failure_v1.json',dict(receipt=ref(receipt),no_successful_energy_claim=True));return
        launch=read(directory/'launch.json');inner=read(directory/'worker/launch.json');summary=read(directory/'worker/summary.json')
        assert launch['boot_id']==boot==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'Never join cumulative counters across boots'
        stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
        if delay>0:time.sleep(delay+.01)
        tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
        records=[json.loads(line) for line in (directory/'worker/energy.jsonl').read_text().splitlines() if line.strip()]
        interval=whole.interval(inner,summary,launch['uuids'],records,tail)
        write(A/f'cache33_{stage}_long_seed7_energy_tail_v1.json',dict(records=tail,job=ref(directory/'job.json'),receipt=ref(receipt),
            inner_launch=ref(directory/'worker/launch.json'),summary=ref(directory/'worker/summary.json'),trace=ref(directory/'worker/energy.jsonl'),
            boot_id=boot,GPU_UUIDs=launch['uuids'],end_upper_ns=stop,helper=ref(H/'large_sft_whole_job_energy.py'),interval=interval,
            unrelated_work_in_post_receipt_bracket_only_widens_upper_bound=True,actual_runtime_and_quality_qualified=False))
        print(json.dumps(dict(stage=stage,whole_controller_energy_bracketed=True)),flush=True)


if __name__=='__main__':main()
