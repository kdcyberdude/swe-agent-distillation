"""Prepare one short native ADK screen of bounded workspace setup."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_setup8_b128_w240_m120_v73'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_setup8_b128_w240_m120_v73')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
prior=BASE/'preparation/native_b128_ram188_CPU_tokens_w240_m600_v64'
spec,job=read(prior/'run_spec.json'),read(prior/'job.json')
assert '33 passed' in (BASE/'preparation/setup_admission_v71_full_ADK_CPU.txt').read_text()
assert read(BASE/'runs_archive_integrity_v72/closed_audit.json')['all_passed']
assert read(prior/'closed_audit.json')['metrics']['task_errors']==31
PREP.mkdir();ART.mkdir()
for name,digest in spec['prepared_sources_sha256'].items():
    source=Path(spec['prepared'])/name;assert sha(source)==digest
    target=ART/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
for name in ['runtime.py','setup_admission.py']:
    shutil.copyfile(ROOT/'benchmarks/official_adk'/name,ART/name)
config=read(ART/'run-config.json');config.update(port=20673,minutes=6,workspace_setup_slots=8)
assert config['cpu_threads']==24 and config['memory_gib']==188 and '--profiler-config' not in config['vllm_extra_args']
write(ART/'run-config.json',config)
names=[*spec['prepared_sources_sha256'],'setup_admission.py']
spec.update(prepared=str(ART),records=str(BASE/'runs_native_setup8_b128_w240_m120_v73'),measurement_seconds=120,
    prepared_sources_sha256={name:sha(ART/name) for name in names},
    user_policy='Original V64 native QAT/BF16/B128x6/API6/P8192/RAM188/shared24CPU/32K/adaptive17K/sampling,240warm+120s. Only cap simultaneous native workspace setup at8 via blocking per-process file locks; release after native baseline commit, exceptions or actor exit. Same original commands/timeouts, selected tasks and GPU routing. Preserve token/CPU observations and all hardware/evidence, no Torch trace. No speculation, quality or sustained MFU qualification.')
write(PREP/'run_spec.json',spec)
plan=dict(reason='V64 useful MFU16.13% over600s, with31 native extraction failures, no context/OOM/throttle errors, and observed ext4 journal waits. All six affected original archives pass CRC/tar checks. Need a bounded setup-concurrency comparison before another600s attempt.',
    intervention='Eight blocking setup slots shared across original actor forks. Native SDK wheel setup, extraction, installation and baseline commit run unchanged inside slots. Inference/tools/grading after setup have no setup gate. Existing overall deadlines include slot wait; command timeout remains300s. No busy polling, new model, arithmetic, precision or sampling change.',
    CPU='33 actual-SDK runtime/process tests pass; validates native call arguments/results, default-disabled evaluator behavior, release/restoration on failure, and real fork serialization. Six original archives pass twelve CRC/tar commands in13.80s, preserving bytes and metadata.',
    cost_bound='One exclusiveGPU0-5 job/exclude6;24CPU/188GiB container/208GiB queue;240s warm+120s measured/1200s outer. Short screen is needed because synthetic CPU tests cannot reproduce768-lane filesystem contention or establish GPU effects. Wait behind existing queue owners; no concurrent experiment during the window.',
    decision='Inspect original error count, actual acquired/released slot events, context/summary success, useful work, same-window hardware/CPU counters and resource limits. Stop a clearly negative candidate; only a clean promising result warrants a later600s interval. Dynamic trajectories prevent a causal fixed-input speedup claim. Quality remains unqualified under the declared paired protocol.')
write(PREP/'admission_decision.json',plan)
for name in names:
    target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,target)
allowed={str(ROOT/p) for p in ['benchmarks/official_adk/runtime.py','benchmarks/tests/test_official_adk_runtime.py']}
assert {p for p,h in job['source_sha256'].items() if sha(Path(p))!=h}<=allowed
paths=[Path(p) for p in job['source_sha256']]
paths += [Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json',ROOT/'benchmarks/official_adk/setup_admission.py',ROOT/'benchmarks/tests/test_adk_setup_admission.py',BASE/'preparation/setup_admission_v71_full_ADK_CPU.txt',BASE/'runs_archive_integrity_v72/closed_audit.json',BASE/'preparation/workspace_extract_failures_v64.json',BASE/'preparation/serving_IO_evidence_v65.json']
paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
job.update(label='adk-e2b-qat-native-setup8-b128-api6-ram188-w240-m120-20261017-v73',timeout_seconds=1200,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
    source_sha256={str(p):sha(p) for p in paths},decision=plan['reason']+' '+plan['cost_bound']+' '+plan['decision'])
validate(job);write(PREP/'job.json',job)
print('Prepared',PREP/'job.json','source pins',len(job['source_sha256']))
