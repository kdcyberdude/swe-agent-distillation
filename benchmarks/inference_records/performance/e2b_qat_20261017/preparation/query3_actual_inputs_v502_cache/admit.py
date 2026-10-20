"""Admit actual-input GPU diagnostics only after the exact CPU import proof."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    recipe=read(HERE/'import_CPU_job.json')
    job=QUEUE/recipe['label']
    assert read(job/'job.json')==recipe
    if not (job/'receipt.json').exists():
        launch=read(job/'launch.json') if (job/'launch.json').exists() else None
        print(json.dumps(dict(GPU_admitted=False,reason='CPU import has no terminal receipt',
            CPU_label=recipe['label'],pid=launch['pid'] if launch else None)))
        raise SystemExit(0)
    receipt,report=read(job/'receipt.json'),read(job/'worker/report.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation')
    assert read(job/'launch.json')['source_sha256']==recipe['source_sha256']
    for path,digest in recipe['source_sha256'].items():
        assert sha(path)==digest and sha(job/'sources'/digest)==digest
    assert report['passed'] and report['actual_installer_imports_and_source_guards_passed']
    assert report['combined_local_policy_installed'] and report['policy_toggle_preserves_MTP_hooks']
    assert report['native_forwarding_bodies_mocked'] and not report['CUDA_initialized']
    assert report['GPU_calls']==0
    runtime=report['fixture_runtime']
    assert runtime['drafts']==2 and runtime['shared_embeddings']
    assert runtime['target_dtype']==runtime['draft_dtype']=='torch.bfloat16'
    assert runtime['successful_native_calls']==dict(propose=1,verify=1)
    policy=report['query3_fixture_policy']
    assert policy['installed'] and policy['enabled'] and not policy['effective_enabled']
    assert policy['worker_source_sha256']==sha(ROOT/'benchmarks/training_perf/inference_adk_qat_query3_actual_worker.py')
    closed=HERE/'import_closed.json'
    if not closed.exists():
        loader=importlib.util.spec_from_file_location('archive_CPU',HERE.parent/'retain_closed_setup_v490.py')
        archive=importlib.util.module_from_spec(loader)
        loader.loader.exec_module(archive)
        retained=archive.retain(recipe['label'],'runs_query3_actual_import_CPU_v502_cache')
        with closed.open('x') as stream:
            stream.write(json.dumps(dict(passed=True,CPU_source_pins_verified=len(recipe['source_sha256']),
                original_CPU_receipt=receipt,actual_report=report,CPU_archive=retained,
                CUDA_initialized=False,native_bodies_mocked=True,model_or_quality_qualified=False),indent=2)+'\n')
    else:
        saved=read(closed)
        assert saved['passed'] and saved['actual_report']==report and saved['original_CPU_receipt']==receipt
    if (HERE/'GPU_enqueue.json').exists():
        for arch in ('sm120','sm89'):
            candidate=read(HERE/f'{arch}_job.json')
            assert read(QUEUE/candidate['label']/'job.json')==candidate
        print(json.dumps(dict(already_registered=True,GPU_admitted=True)))
        raise SystemExit(0)
    jobs=[]
    for arch in ('sm120','sm89'):
        candidate=read(HERE/f'{arch}_job.json')
        spec=read(HERE/f'{arch}_spec.json')
        assert all(sha(path)==digest for path,digest in spec['source_sha256'].items())
        assert all(sha(path)==digest for path,digest in candidate['source_sha256'].items())
        state=subprocess.run([sys.executable,'-B',str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],
            capture_output=True,text=True,timeout=40)
        state.check_returncode()
        status=json.loads(state.stdout)
        exists=(QUEUE/candidate['label']).exists()
        if exists:
            assert read(QUEUE/candidate['label']/'job.json')==candidate
            stdout='already registered; original handle preserved'
        else:
            process=subprocess.run([sys.executable,'-B',str(ROOT/'benchmarks/training_perf/gpu_queue.py'),
                'enqueue',str(HERE/f'{arch}_job.json')],capture_output=True,text=True,timeout=40)
            process.check_returncode()
            stdout=process.stdout
        jobs.append(dict(architecture=arch,label=candidate['label'],source_pins=len(candidate['source_sha256']),
            original_running=status['running'],original_pending=status['pending'],enqueue_stdout=stdout))
    with (HERE/'GPU_enqueue.json').open('x') as stream:
        stream.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            CPU_import_qualified=True,CPU_proof_sha256=sha(closed),jobs=jobs,FIFO_preserved=True,
            original_failed_token_witnesses_unchanged=True,no_serving_or_quality_promotion=True),indent=2)+'\n')
    print(json.dumps(dict(GPU_admitted=True,labels=[row['label'] for row in jobs])))
