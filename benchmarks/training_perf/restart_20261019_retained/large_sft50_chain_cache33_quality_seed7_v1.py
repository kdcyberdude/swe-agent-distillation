"""Quiet matched-quality successor, admitted only by a closed above50 interval."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
PRODUCER=20346
LABEL='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'


def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def ticks(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]


def admit(proof):
    assert proof['passed'] and proof['actual_GPU_execution_source_and_all_update_diagnostics_verified']
    assert proof['seed']==7 and proof['updates'] in (12,13) and proof['total_cache_sites']==33
    measured=proof['measurement'];interval=measured['common600']
    assert interval['end_ns']-interval['start_ns']==600_000_000_000
    assert measured['all_ten_minute_windows_reported'] and measured['same_window_counters_and_energy_complete']
    assert measured['conservative_measured_MFU_above50'] and measured['useful_work']['conservative_interval_above50']
    return proof['updates']


def main():
    began=time.monotonic();candidate=Q/LABEL;watch=A/'cache33_sustained_seed7_watcher_v4.json'
    producer_ticks=ticks(PRODUCER)
    assert any(arg.endswith(b'large_sft50_prepare_cache33_sustained_seed7_v4.py') for arg in Path(f'/proc/{PRODUCER}/cmdline').read_bytes().split(b'\0'))
    archive=A/'research_sources'/Path(__file__).name
    with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
    state=dict(schema='large_sft_cache33_quality_chain_v1',chain_PID=os.getpid(),producer_PID=PRODUCER,
        producer_start_ticks=producer_ticks,source=ref(archive),poll_seconds=60,total_bound_seconds=21600,
        native_control_started=False,candidate_evaluation_started=False,MFU_qualified=False,training_quality_qualified=False)
    write(A/'cache33_quality_chain_seed7_start_v1.json',state)
    print(json.dumps(dict(chain_PID=os.getpid(),poll_seconds=60,requires_closed_actual_above50=True)),flush=True)
    try:
        while not watch.exists():
            assert time.monotonic()-began<7200,'Inspect original bounded producer; do not restart it'
            if (candidate/'receipt.json').exists():assert read(candidate/'receipt.json')['exit_code']==0,'Failed candidate; native quality not admitted'
            if not (candidate/'job.json').exists():assert ticks(PRODUCER)==producer_ticks,'Preparation ended before enqueue'
            time.sleep(60)
        closed=read(watch);assert closed['receipt']['exit_code']==0 and closed['reader_exit_code']==0
        proof_path=A/'cache33_sustained_seed7_readout_v4.json';updates=admit(read(proof_path));state['candidate']=ref(proof_path)
        for stage in ('native','eval'):
            script=H/'restart_20261019_retained'/f'large_sft50_prepare_cache33_{stage}_seed7_v1.py'
            state[('native_control' if stage=='native' else 'candidate_evaluation')+'_started']=True
            with (A/f'cache33_quality_chain_{stage}_seed7_v1.log').open('x') as log:
                run=subprocess.run([sys.executable,str(script)],cwd=R,stdout=log,stderr=subprocess.STDOUT,
                    timeout=max(1,21600-(time.monotonic()-began)))
            state[stage+'_preparer_exit_code']=run.returncode;assert run.returncode==0,'Inspect retained GPU/reader failure; no successful GPU repeat'
            if stage=='native':
                native=read(A/'cache33_native_long_seed7_readout_v1.json')
                assert native['passed'] and native['seed']==7 and native['updates']==updates
        score_path=A/'cache33_long_eval_seed7_readout_v1.json';score=read(score_path)
        state.update(complete=True,quality_pair=ref(score_path),single_seed_longer_quality_passed=score['longer_heldout_endpoint_passed'])
    except BaseException as error:
        state.update(complete=False,error=f'{type(error).__name__}: {error}');raise
    finally:
        state['wall_seconds']=time.monotonic()-began;write(A/'cache33_quality_chain_seed7_terminal_v1.json',state)
        print(json.dumps(dict(complete=state['complete'],error=state.get('error'),single_seed_quality_passed=state.get('single_seed_longer_quality_passed'))),flush=True)


if __name__=='__main__':main()
