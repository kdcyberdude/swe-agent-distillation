"""Freeze the quality-qualified native-one configuration for continuous600s MFU."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
HERE = BASE/'preparation'
PRIOR = HERE/'native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP = HERE/'native_MTP1_w480_m600_mem96_goal45_fd_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP1_w480_m600_mem96_goal45_fd_v502_cache')
CODE = ROOT/'benchmarks/training_perf'
sys.path.insert(0, str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp1_adk import validate_inputs


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def derive(source, target, pairs):
    text = source.read_text();changes = []
    for before, after in pairs:
        count = text.count(before);assert count > 0, before
        text = text.replace(before, after)
        changes.append(dict(before=before, after=after, count=count))
    with target.open('x') as stream:stream.write(text)
    compile(text, str(target), 'exec')
    return dict(source=str(source), source_sha256=sha(source), target=str(target),
                target_sha256=sha(target), replacements=changes)


def main():
    quality_prep = HERE/'quality_MTP1_energy_mem96_goal45_v502_cache'
    quality_path = quality_prep/'closed_audit_goal45_v502_cache.json'
    quality = read(quality_path)
    assert quality['passed'] and quality['full_corpus_complete'] and quality['examples'] == 1501
    assert quality['paired_quality_passed'] and quality['candidate_frozen_benchmark_and_numerical_passed']
    assert quality['prefix_cache']['APC_enabled_all_six'] and quality['whole_job_energy']['valid']
    quality_cpu = read(quality_prep/'audit_job.json')
    quality_gpu = read(quality_prep/'job.json')
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    for job in (quality_cpu, quality_gpu):
        receipt = read(queue/job['label']/'receipt.json')
        assert receipt['exit_code'] == 0 and not receipt['timed_out']
    quality_revision = subprocess.check_output(['git','log','-1','--format=%H','--',str(quality_path)], cwd=ROOT, text=True).strip()
    committed = subprocess.check_output(['git','show',quality_revision+':'+str(quality_path.relative_to(ROOT))], cwd=ROOT)
    assert hashlib.sha256(committed).hexdigest() == sha(quality_path)
    spec, oldjob = read(PRIOR/'run_spec.json'), read(PRIOR/'job.json')
    for filename, expected in oldjob['source_sha256'].items():assert sha(filename) == expected, filename
    PREP.mkdir(exist_ok=False);RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared';prepared.mkdir()
    for filename, expected in spec['prepared_sources_sha256'].items():
        source = PRIOR/'prepared_sources'/filename;assert sha(source) == expected
        target = prepared/filename;target.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(source,target)
    before = read(prepared/'run-config.json')
    quality_config = read(quality_prep/'prepared_sources/run-config.json')
    assert quality_config['gpu_memory_utilization'] == .96
    inverse_quality = deepcopy(quality_config)
    inverse_quality['gpu_memory_utilization'] = before['gpu_memory_utilization']
    inverse_quality.update({key:before[key] for key in ('port','compaction_state_dir')})
    assert inverse_quality == before
    config = deepcopy(before)
    state = RUNTIME/'compaction_state';state.mkdir()
    initial = HERE/'host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    shutil.copyfile(initial,state/'state.json')
    config.update(minutes=18,port=24080,compaction_state_dir=str(state),gpu_memory_utilization=.96)
    inverse = deepcopy(config);inverse.update({key:before[key] for key in ('minutes','port','compaction_state_dir','gpu_memory_utilization')})
    assert inverse == before
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes = {filename:sha(prepared/filename) for filename in spec['prepared_sources_sha256']}
    assert {key for key in hashes if hashes[key] != spec['prepared_sources_sha256'][key]} == {'run-config.json'}
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact frozen maintained source bundle.\n!prepared_sources/submission.zip\n')
    binding = dict(report=str(quality_path),report_sha256=sha(quality_path),
        committed_report_revision=quality_revision,quality_GPU_label=quality_gpu['label'],
        quality_GPU_job_sha256=sha(quality_prep/'job.json'),
        quality_CPU_label=quality_cpu['label'],quality_CPU_job_sha256=sha(quality_prep/'audit_job.json'),
        original_floor=dict(gsm8k=1088,humaneval=115,retrieval=18))
    policy = 'The independently audited memory96 nativeMTP1 must pass every original frozen1501 score floor: GSM1088/1319,HumanEval115/164,retrieval18/18,zero positive loss margin and unchanged original reference. This preparer requires the actual committed memory96 quality report and terminal0 GPU/CPU receipts before creating any runtime. The previous memory97 quality pass and failed startup remain historical and are not transferred to memory96. Exact original MTP1 model/precision/helpers/32K combined context/sampling/caps/task weights/APC and numerical proofs remain. The only serving change from the valid memory97 short screen is native memory utilization.96; only duration10->18minutes and fresh port/state namespaces additionally change. Memory96 must match the quality-qualified serving configuration. Same QAT/BF16 target,BF16assistant,standard verifier,V2/uni/async,M32/local2D/q5,P32768/CG640/.03watermark,TP1PP1DP6API6, B128/768lanes/setup16/26CPU200GiBDocker/FD4096/exact14Kinitial state. One exclusiveGPUs0-5 controlled run,480s warmup and600 continuous measured seconds,26CPU208GiBqueue/1800souter with64/16GiB disk guards. Conservative useful native-step MFU must strictly exceed45 overall and in every one of ten60s windows, with original source/work/APC/full-campaign zero-preemption/context/task/complete-retention guards and same-window prefill/generation,power/energy,DRAM/PCIe metrics. No selective windows or retry until pass; accept and retain every outcome. Desktop services,owners,FIFO andGPU6 remain untouched. Report actual prompt occupancy;32K ceiling does not imply uniform useful32K. Original finite proxy scores, population uncertainty andADK task accuracy stay separate. Whole-quality costs come from the new actual pair; a failed nativeA/A floor precludes equivalent-quality saving claims. Preparation itself qualifies no result.'
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,measurement_seconds=600,
        records=str(BASE/'runs_native_MTP1_w480_m600_mem96_goal45_fd_v502_cache'),
        frozen_quality_evidence=binding,user_policy=policy)
    assert spec['warmup_seconds'] == 480
    validate_inputs(spec);write(PREP/'run_spec.json',spec)
    probes = []
    try:
        for port in range(24080,24086):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    cpu = deepcopy(read(PRIOR/'CPU_preparation.json'))
    cpu.update(configuration_exact_inverse=True,only_config_changes=['minutes','port','compaction_state_dir','gpu_memory_utilization'],
        unchanged_quality_serving_configuration=True,quality_evidence=binding,initial_state_sha256=sha(initial))
    write(PREP/'CPU_preparation.json',cpu)
    write(PREP/'contract.json',dict(user_target_MFU_percent=45,strictly_greater=True,
        warmup_seconds=480,continuous_measured_seconds=600,required_minute_windows=10,policy=policy))
    (PREP/'README.md').write_text('# Quality-qualified native-one sustained >45% qualification\n\n'+policy+'\n')
    oldkind='native_MTP1_P32768_CG640_mem97_wm3_fd';newkind='native_MTP1_w480_m600_mem96_goal45_fd'
    positive=HERE/'retain_and_audit_v502_mtp1_sustained45_mem96.py'
    per_gpu=HERE/'retain_and_audit_v502_mtp1_sustained45_mem96_gpu.py'
    hook="""    from inference_adk_qat_readout import sustained_above
    binding=prepared_spec['frozen_quality_evidence']
    quality_path=Path(binding['report']);assert sha(quality_path)==binding['report_sha256']
    quality=read(quality_path)
    assert quality['passed'] and quality['full_corpus_complete'] and quality['examples']==1501
    assert quality['paired_quality_passed'] and quality['candidate_frozen_benchmark_and_numerical_passed']
    assert quality['checkpoint_sha256']==prepared_spec['checkpoint_files']['model.safetensors']['sha256']
    for kind,minimum in binding['original_floor'].items():assert quality['scores'][kind]['correct']>=minimum
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    for kind in ('GPU','CPU'):
        dependency=queue/binding['quality_'+kind+'_label']
        assert sha(dependency/'job.json')==binding['quality_'+kind+'_job_sha256']
        finished=read(dependency/'receipt.json');assert finished['exit_code']==0 and not finished['timed_out']
    result.update(sustained_600seconds=bool(measurement['valid_600second_window']),
        paired_quality_passed=True,frozen_quality_evidence=binding,
        goal_target_MFU_percent=45,sustained_above45=sustained_above(measurement,45),
        quality_qualified_above45=sustained_above(measurement,45))
"""
    changes=[derive(HERE/'retain_and_audit_v502_mtp1.py',positive,[(oldkind,newkind),
        (' == .97',' == .96'),
        ("result['actual_memory_fraction'] = .97","result['actual_memory_fraction'] = .96"),
        ('--gpu-memory-utilization=0.9700','--gpu-memory-utilization=0.9600'),
        ('end - begin == 120','end - begin == 600'),
        ('retain_and_audit_v502_mtp1_gpu.py','retain_and_audit_v502_mtp1_sustained45_mem96_gpu.py'),
        ("    write(prep/'closed_audit_v502_cache.json', result)\n",hook+"    write(prep/'closed_audit_v502_cache.json', result)\n"),
        ('Short120s dynamic-trajectory screen after480s warmup.','Continuous600s dynamic-trajectory interval after480s warmup.'),
        ('no600s/all-ten-minute qualification.','Original frozen proxy quality passes; all-ten-minute45 qualification is reported separately.')]),
        derive(HERE/'retain_and_audit_v502_mtp1_gpu.py',per_gpu,[(oldkind,newkind)])]
    write(PREP/'closure_derivation.json',dict(passed=True,source_derivations=changes,
        all_original_work_hardware_source_APC_context_task_preemption_guards_preserved=True,
        actual_quality_binding_and_strict_generic45_gate_added=True))
    extras=[Path(__file__),positive,per_gpu,quality_path,quality_prep/'job.json',quality_prep/'audit_job.json',
        CODE/'inference_adk_qat_readout.py',*[p for p in PREP.rglob('*') if p.is_file()]]
    pins={**oldjob['source_sha256'],**{str(p):sha(p) for p in extras}}
    job=deepcopy(oldjob)
    job.update(label='adk-e2b-qat-native-MTP1-w480-m600-mem96-goal45-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_mtp1_adk.py'),
                 '--spec',str(PREP/'run_spec.json'),'--output','{output}'],source_sha256=pins,decision=policy)
    validate(job);write(PREP/'job.json',job)
    audit=deepcopy(read(PRIOR/'closure_job.json'))
    audit.update(label='adk-e2b-qat-native-MTP1-sustained45-mem96-closure-CPU-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_retention_run.py'),
                 '--script',str(positive),'--output','{output}'],
        source_sha256={**audit['source_sha256'],**pins,str(PREP/'job.json'):sha(PREP/'job.json')},
        decision='CPU2/8GiB/300s after matching terminal0 sustained native1 run. Preserve all original '
            'source/useful-work/hardware/APC/zero-preemption/context/task/complete-retention guards and '
            'six-rank conservation. Bind the independently closed original frozen quality pass; evaluate '
            'strict>45 over all600s and every one of ten60s windows with the unchanged generic readout. '
            'Below-target results remain failed milestones, not selected/retried windows.')
    validate(audit);write(PREP/'closure_job.json',audit)
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    print(json.dumps(dict(prepared=True,GPU_enqueued=False,source_pins=len(pins),quality_passed=True,
        warmup_seconds=480,measurement_seconds=600,strict_goal_target=45,all_runtime_helpers_unchanged=True)))


if __name__=='__main__':
    main()
