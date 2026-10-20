"""Prepare a longer warm-up after measured initial actor-load incompleteness."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_mmap_local2d_setup8_b128_w480_m120_v161'
ARTIFACT=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_mmap_local2d_setup8_b128_w480_m120_v161')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    prior=BASE/'preparation/mmap_ledger_local2d_setup8_w240_m120_v101'
    spec,job=[json.loads((prior/name).read_text()) for name in ['run_spec.json','job.json']]
    controller=ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    assert all(Path(p)==controller or sha(p)==digest for p,digest in job['source_sha256'].items())
    old_controller=BASE/'runs_mmap_ledger_local2d_setup8_w240_m120_v101/20261018T025523Z-ee24d79f/source_snapshots'/job['source_sha256'][str(controller)]
    old=old_controller.read_text()
    expected=old.replace("            settings['step_observer_source_sha256'] = spec['prepared_sources_sha256']['inference_adk_qat_scheduler.py']",
        "            observer = spec.get('step_observer_source', 'inference_adk_qat_scheduler.py')\n            settings['step_observer_source_sha256'] = spec['prepared_sources_sha256'][observer]")
    assert expected==controller.read_text() and spec.get('step_observer_source','inference_adk_qat_scheduler.py')=='inference_adk_qat_scheduler.py'
    proof_dir=BASE/'runs_initial_actor_load_CPU_v156';proof=json.loads((proof_dir/'worker/completion.json').read_text())
    assert proof['passed'] and sum(r['offered_by_measurement_start'] for r in proof['per_rank'])==485
    PREP.mkdir(exist_ok=False);ARTIFACT.mkdir(exist_ok=False)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=ARTIFACT/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    config=json.loads((ARTIFACT/'run-config.json').read_text());before=json.loads(json.dumps(config))
    assert config['minutes']==6 and '--speculative-config' not in config['vllm_extra_args']
    assert '--compilation-config' not in config['vllm_extra_args'] and config['workspace_setup_slots']==8
    config.update(minutes=10,port=20761)
    assert {k for k in config if config[k]!=before[k]}=={'minutes','port'}
    write(ARTIFACT/'run-config.json',config)
    spec.update(prepared=str(ARTIFACT),records=str(BASE/'runs_native_mmap_local2d_setup8_b128_w480_m120_v161'),
        warmup_seconds=480,measurement_seconds=120,
        prepared_sources_sha256={name:sha(ARTIFACT/name) for name in spec['prepared_sources_sha256']},
        user_policy='Original V101 non-speculative native V2/QAT/BF16/32K/adaptive16K, rank-grouped B128x6/API6/P8192/setup8/local2D/global-native and original sampling/tools. Extend only initial warmup240->480 seconds; recurring setup/tool/serving waits remain included. Current controller default selects the same observer SHA as V101. Measurement-protocol control, not an isolated optimization speedup or quality qualification.')
    write(PREP/'run_spec.json',spec)
    decision=dict(reason='Byte-verified V120 actor audit finds only485 of768 lanes had offered inference when timing began; GPU4/5 offered21/4 respectively. This undermines interpreting the short interval as fully supplied initial load. Prepare an unchanged non-speculative V101 control with480s warmup and120s measured. Audit first offered coverage at both boundaries; do not assume that offered load proves continuous readiness or attribute all stalls to startup.',
        cost='GPUs0-5 exclusive;GPU6 excluded;24CPU/188GiB container/208GiB queue;480warm+120measured,1800s outer. Keep pending bounded M32 operation tests ahead of this control; do not enqueue it before those diagnostics are admitted.',
        checks=['All source/weights/image/observer/hardware coverage pins','Actual initial offered-load coverage at measurement boundaries','Useful MFU and both minutes, uncached prefill, sampled/completed output, board watts/energy and DRAM/PCIe','Actual contexts/summaries/32K cap and persisted compaction; no model-quality or600s claim'])
    write(PREP/'admission_decision.json',decision)
    delta=subprocess.run(['diff','-u',str(old_controller),str(controller)],capture_output=True,text=True)
    (PREP/'controller_default_observer_only.diff').write_text(delta.stdout)
    for name in spec['prepared_sources_sha256']:
        target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ARTIFACT/name,target)
    paths=[Path(p) for p in job['source_sha256']]+[Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json',PREP/'controller_default_observer_only.diff']
    paths += [p for p in proof_dir.rglob('*') if p.is_file()]
    paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-native-mmap-local2d-setup8-b128-w480-m120-20261018-v161',timeout_seconds=1800,
        source_sha256={str(p):sha(p) for p in paths},decision=decision['reason']+' '+decision['cost'])
    job['command'][job['command'].index('--spec')+1]=str(PREP/'run_spec.json');write(PREP/'job.json',job)
    print(PREP/'job.json')


if __name__=='__main__':main()
