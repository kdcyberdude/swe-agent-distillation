"""Recover a pre-model native-control cache dependency without repeating benchmark items."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent
PRIOR=HERE/'quality_native_AA_v693'
PREP=HERE/'quality_native_AA_v710'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20));signal.alarm(45)
    s=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
    old_spec=h.read(PRIOR/'run_spec.json');old_job=h.read(PRIOR/'job.json')
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old_job['label']
    receipt=h.read(queue/'receipt.json');assert receipt['exit_code']==1 and not receipt['timed_out']
    assert not (queue/'worker/campaign_location.json').exists()
    log=(queue/'log.txt').read_text()
    assert 'FileNotFoundError' in log and 'compiler_seed_profile_v8/manifest.json' in log
    runs=[path for path in (Path(old_spec['prepared'])/'runs').iterdir() if path.is_dir()]
    assert len(runs)==1 and not (runs[0]/'functional').exists() and not (runs[0]/'server-ready.json').exists()
    failure=BASE/'runs_quality_native_AA_v693_failure'/runs[0].name;failure.mkdir(parents=True)
    for name in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(queue/name,failure/name)
    for name in ('sources','worker'):shutil.copytree(queue/name,failure/name)
    shutil.copytree(PRIOR/'prepared_sources',failure/'prepared_sources')
    for name in ('config.json','server_config.json','server.log','vllm_native.log','summary.json','progress.jsonl','submission.zip'):
        path=runs[0]/name
        if path.is_file():assert not path.is_symlink();shutil.copyfile(path,failure/name)
    for path,digest in old_job['source_sha256'].items():assert h.sha(path)==h.sha(failure/'sources'/digest)==digest
    h.write(failure/'failure_classification_v710.json',dict(preserved=True,
        stage='compiler seed validation before serving Docker launch and before functional callback',
        functional_requests=0,functional_outputs=0,model_launched=False,
        original_source_pins_verified=len(old_job['source_sha256']),retired_compile_cache=old_spec['compile_cache'],
        raw_run=str(runs[0]),scope='Setup failure only. No benchmark example or score was attempted; '
            'correct the missing optional cache reference with preserved compiler guards, not a benchmark retry.'))
    PREP.mkdir();runtime=ART/'prepared_quality_native_AA_v710';runtime.mkdir()
    target=runtime/'prepared';shutil.copytree(PRIOR/'prepared_sources',target)
    state=runtime/'compaction_state';state.mkdir()
    shutil.copyfile(HERE/'host_supply_restored_v476/compaction_state_initial.json',state/'state.json')
    before=h.read(target/'run-config.json');config=deepcopy(before)
    config.update(port=22572,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse.update({key:before[key] for key in ('port','compaction_state_dir')})
    assert inverse==before
    (target/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    spec=deepcopy(old_spec);cache=h.read(HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/run_spec.json')['compile_cache']
    manifest_path=Path(cache['directory'])/'manifest.json';assert h.sha(manifest_path)==cache['manifest_sha256']
    manifest=h.read(manifest_path)
    assert manifest['image_id']==spec['image_id']
    assert manifest['checkpoint_config_sha256']==spec['checkpoint_files']['config.json']['sha256']
    for row in manifest['files']:
        relative=Path(row['relative']);assert not relative.is_absolute() and '..' not in relative.parts
        assert (Path(cache['directory'])/relative).stat().st_size==row['bytes']
    spec.update(prepared=str(target),records=str(BASE/'runs_quality_native_AA_v710'),compile_cache=cache)
    spec['prepared_sources_sha256']['run-config.json']=h.sha(target/'run-config.json')
    policy=('One corrected native A/A diagnostic after original693stopped before Docker/model/functional '
        'execution on the retired profile-v8compiler cache. Zero benchmark requests/outputs were made. '
        'Use the already retained recovered-v17seed matching the exact image/checkpoint configuration; '
        'original per-file compiler-manifest SHA/size guards execute unchanged before serving. All '
        'native serving sources/configuration,1501frozen inputs, physical routing, serial-per-replica '
        'reference mode, T0/seed42, natural caps, host grader and original higher reference stay fixed. '
        'No benchmark-driven retry or reference replacement. Effective model policy unchanged; only '
        'fresh namespaces and a validated optional compiler cache reference differ. Target MTP2may '
        'complete before this corrected control; report actual order and serving variation. Same '
        '1800s/26CPU/208GiBqueue, original native Docker limits, exclusive0-5/no6, APCall-sixreadbacks '
        'and24GiBdisk admission. No quality, sustained MFU or equivalent-quality performance promotion.')
    spec['user_policy']=policy
    shutil.copytree(target,PREP/'prepared_sources');h.write(PREP/'run_spec.json',spec)
    h.write(PREP/'cache_recovery_v710.json',dict(passed=True,original_failure_record=str(failure),
        original_attempted_benchmark_requests=0,old_cache=old_spec['compile_cache'],new_cache=cache,
        cache_manifest_image_checkpoint_verified=True,cache_files_stat_verified=len(manifest['files']),
        cache_bytes=sum(row['bytes'] for row in manifest['files']),full_cache_file_SHA_guard_preserved_at_worker=True,
        original_native_configuration_inverse_except_namespace=True,original_frozen_corpus_and_reference_unchanged=True,
        original_failed_serving_source_pins=len(old_job['source_sha256']),GPU_enqueued=False))
    (PREP/'README.md').write_text('# Corrected original-native A/A setup\n\n'+policy+'\n')
    job=deepcopy(old_job);job.update(label='adk-e2b-qat-native-AA-full-quality-20261020-v710',decision=policy)
    job['command'][job['command'].index('--spec')+1]=str(PREP/'run_spec.json')
    for path in (Path(__file__),PRIOR/'job.json',HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/run_spec.json',
                 *[p for p in PREP.rglob('*') if p.is_file()]):job['source_sha256'][str(path)]=h.sha(path)
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'));from gpu_queue import validate
    validate(job);h.write(PREP/'job.json',job)
    entry=ROOT/'benchmarks/training_perf/inference_adk_qat_quality_AA_recovered_audit.py'
    proof=h.derive(ROOT/'benchmarks/training_perf/inference_adk_qat_quality_v2_audit.py',entry,[
        ('quality_native_AA_v693','quality_native_AA_v710')])
    h.write(PREP/'audit_derivation_v710.json',dict(passed=True,derivation=proof,
        original_all1501_request_routing_usage_cap_source_grade_accounting_APC_guards_unchanged=True))
    audit=deepcopy(h.read(PRIOR/'audit_job_v705.json'))
    audit.update(label='adk-e2b-qat-native-AA-v710-audit-CPU-20261020-v710',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--prep',str(PREP),'--output','{output}'],
        source_sha256={**audit['source_sha256'],**job['source_sha256']})
    for path in (entry,PREP/'audit_derivation_v710.json',PREP/'job.json'):audit['source_sha256'][str(path)]=h.sha(path)
    validate(audit);h.write(PREP/'audit_job_v710.json',audit)
    print(json.dumps(dict(prepared=True,original_failure_model_requests=0,cache_files=len(manifest['files']),
                         cache_bytes=sum(row['bytes'] for row in manifest['files']),GPU_enqueued=False)))
