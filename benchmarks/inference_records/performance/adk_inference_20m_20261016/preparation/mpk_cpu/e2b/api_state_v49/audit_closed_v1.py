"""Retain and independently assess the exact completed native-only API probe."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
LABEL='adk-e2b-native-api-state-20261017-v49'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only closure')
    jobdir=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt=read(jobdir/'receipt.json');job=read(jobdir/'job.json')
    path=ART/'e2b_API_state_candidate_v49/spec.json';spec=read(path)
    if receipt['label']!=LABEL or job['label']!=LABEL or spec['label']!=LABEL or job['command'][job['command'].index('--spec')+1]!=str(path) or job['command'][job['command'].index('--spec-sha256')+1]!=sha(path):raise ValueError('Terminal receipt/job does not bind this exact probe')
    for digest in set(job['source_sha256'].values()):
        if sha(jobdir/'sources'/digest)!=digest:raise ValueError('Queue source snapshot changed')
    worker=ART/'e2b_API_state_v49/worker';location=read(worker/'campaign_location.json');run=Path(location['directory'])
    if not run.is_relative_to(ART/'e2b32k_API_state_v49/runs') or location['spec_sha256']!=sha(path):raise ValueError('Foreign API campaign')
    retained=REC/'e2b_API_state_v49';retained.mkdir(exist_ok=False);manifest=[]
    for base,prefix in ((jobdir,Path('queue')),(worker,Path('worker')),(run,Path('campaign'))):
        for directory,children,files in os.walk(base):
            children[:]=sorted(n for n in children if n not in ('cache','tmp','__pycache__') and not (Path(directory)/n).is_symlink())
            for name in sorted(files):
                source=Path(directory)/name
                if source.is_symlink() or not source.is_file() or source.suffix not in ('.json','.jsonl','.log','.txt','.csv') and not re.fullmatch('[0-9a-f]{64}',name):continue
                relative=prefix/source.relative_to(base);target=retained/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                if sha(source)!=sha(target):raise ValueError('Retained API bytes changed')
                manifest.append(dict(source=str(source),stored_path=str(relative),sha256=sha(target)))
    write(retained/'retention.json',dict(files=manifest,caches_or_model_weights_retained=False))
    failure=read(spec['API_failure']);old_path=next(Path(p) for p in failure['source_sha256'] if p.endswith('/functional/outputs.jsonl'))
    if sha(old_path)!=failure['source_sha256'][str(old_path)]:raise ValueError('Original API response evidence changed')
    expected={(r['dataset'],r['index']):r for r in lines(old_path)}
    calls=lines(run/'api_state_control/requests.jsonl');actual={(r['dataset'],r['index']):r for r in lines(run/'api_state_control/responses.jsonl')}
    if calls!=read(spec['public_input']) or len(actual)!=6 or len(calls)!=6:raise ValueError('Exact original six API requests/responses required')
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'));from inference_quality import numeric_answer
    original=read(spec['baseline_spec']);dataset=original['datasets'][0]
    if sha(dataset['path'])!=dataset['sha256']:raise ValueError('Public GSM8k grading corpus changed')
    tasks=lines(dataset['path']);comparison=[]
    for call in calls:
        key=call['dataset'],call['index'];before=expected[key]['reply']['choices'][0];response=actual[key]['reply'];after=response['choices'][0]
        if actual[key]['rank']!=call['rank'] or response['usage']['prompt_tokens']!=len(call['payload']['prompt']) or response['usage']['completion_tokens']!=len(after['token_ids']) or response['usage']['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Original physical routing or native request work differs')
        answer=numeric_answer(tasks[key[1]]['answer'])
        comparison.append(dict(dataset=key[0],index=key[1],old_tokens=len(before['token_ids']),new_tokens=len(after['token_ids']),token_identical=before['token_ids']==after['token_ids'],text_identical=before['text']==after['text'],finish_identical=before['finish_reason']==after['finish_reason'],old_numeric_correct=numeric_answer(before['text'])==answer,new_numeric_correct=numeric_answer(after['text'])==answer))
    mapping=read(run/'e2b_identity/verified_mapping.json')
    if len(mapping['actual_workers'])!=6 or {r['uuid'] for r in mapping['actual_workers']}!=set(spec['serving_gpu_uuids']):raise ValueError('Actual original six UUID/rank evidence required')
    summary=read(run/'api_state_control/result.json');same=all(r['token_identical'] and r['text_identical'] and r['finish_identical'] for r in comparison)
    if summary['API_control_reproduced']!=same or summary['read_only_state_captured'] or (run/'e2b_state/state.json').exists():raise ValueError('Changed control must not export state')
    for phase in ('before','after'):
        metrics=read(run/('api_state_control/'+phase+'.metrics.json'))['metrics']
        counts=[v for k,v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counts or any(v!=0 for v in counts):raise ValueError('Original raw zero-preemption evidence required')
    report=dict(completed=True,retention_and_request_audit_passed=True,observation_control_passed=same,
        terminal_exit_code=receipt['exit_code'],model_responses=6,original_requests_unchanged=True,actual_six_GPU_mapping_verified=True,
        response_comparison=comparison,exact_responses=sum(r['token_identical'] and r['text_identical'] and r['finish_identical'] for r in comparison),
        diagnostic_numeric_correct=sum(r['new_numeric_correct'] for r in comparison),read_only_state_captured=False,
        full_quality=False,valid_10minute_workload=False,Mirage_executed=False,speed_qualified=False,GPU_successors_admitted=0,
        auditor_sha256=sha(__file__),scope='All six replies are retained and independently graded after generation. Changed control correctly blocks state export; no root cause, full quality, optimization or timing gain is established.')
    write(retained/'closed_audit.json',report);print(json.dumps(report))


if __name__=='__main__':main()
