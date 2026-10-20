"""Freeze one original-native A/A diagnostic and one current-best MTP2 quality run."""
from copy import deepcopy
import hashlib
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
CODE=ROOT/'benchmarks/training_perf'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20));signal.alarm(45)
    sys.path.insert(0,str(CODE))
    from gpu_queue import validate
    from inference_adk_qat_quality import COUNTS,MODEL,inputs,payload
    from inference_adk_qat_quality_benchmark_gate import PROTOCOL
    current=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
    control=read(current/'closed_audit_v502_cache.json')
    assert control['valid_short_screen'] and not control['paired_quality_passed']
    cpu=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-MTP2-quality-v2-bridge-CPU-20261020-v680'
    assert read(cpu/'receipt.json')['exit_code']==0 and read(cpu/'worker/completion.json')['passed']
    cpu_job=read(cpu/'job.json')
    assert all(sha(path)==sha(cpu/'sources'/digest)==digest for path,digest in cpu_job['source_sha256'].items())
    baseline=read(HERE/'quality_api6_b128_v16/run_spec.json')['quality']
    recovered=read(HERE/'frozen_quality_inputs_v697/verified_paths.json')
    assert recovered['passed'] and recovered['cohort_unchanged']
    for item in baseline['datasets']:
        restored=recovered['datasets'][item['name']]
        assert restored['sha256']==item['sha256'] and restored['count']==item['count']
        item['path']=restored['path']
    data,rows=inputs(baseline)
    reference={(row['dataset'],row['index']):row for row in map(json.loads,Path(baseline['reference']).read_text().splitlines())}
    assert sha(baseline['reference'])==baseline['reference_sha256'] and len(reference)==len(rows)==1501
    scores={kind:sum(row['passed'] for row in reference.values() if row['dataset']==kind) for kind in COUNTS}
    assert scores==dict(gsm8k=1088,humaneval=115,retrieval=18)
    initial=HERE/'host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    inherited_job=read(current/'job.json')
    entries=[('quality_native_AA_v693',HERE/'quality_reference_v10',22566,
              CODE/'inference_adk_qat_quality.py','native_AA_diagnostic'),
             ('quality_MTP2_native_control_v692',current,22560,
              CODE/'inference_adk_qat_mtp2_quality_v2.py','current_best_MTP2_candidate')]
    for name,prior,port,entry,kind in entries:
        prep=HERE/name;prep.mkdir()
        spec=read(prior/'run_spec.json');old_prepared=prior/'prepared_sources'
        runtime=ART/('prepared_'+name);runtime.mkdir();target=runtime/'prepared';target.mkdir()
        for relative,digest in spec['prepared_sources_sha256'].items():
            source=old_prepared/relative;assert sha(source)==digest
            destination=target/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination)
        before=read(target/'run-config.json');config=deepcopy(before)
        state=runtime/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
        config.update(port=port,compaction_state_dir=str(state))
        inverse=deepcopy(config);inverse.update({key:before[key] for key in ('port','compaction_state_dir')})
        assert inverse==before
        (target/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
        spec['prepared_sources_sha256']['run-config.json']=sha(target/'run-config.json')
        if kind=='current_best_MTP2_candidate':
            quality=deepcopy(baseline);quality['protocol']=PROTOCOL
            assert spec['batch_size_per_gpu']==128 and config['memory_gib']==200
            assert spec.get('batch_sizes_per_gpu',[128]*6)==[128]*6
            flags=config['vllm_extra_args']
            assert flags[flags.index('--max-num-seqs')+1]=='128'
            assert flags[flags.index('--max-num-batched-tokens')+1]=='32768'
            assert json.loads(flags[flags.index('--speculative-config')+1])['num_speculative_tokens']==2
        else:
            quality=deepcopy(spec['quality']);assert quality['mode']=='reference'
            for item in quality['datasets']:
                restored=recovered['datasets'][item['name']]
                assert item['sha256']==restored['sha256'] and item['count']==restored['count']
                item['path']=restored['path']
            assert quality['requests']==baseline['requests'] and quality['requests_sha256']==baseline['requests_sha256']
            # Original reference mode preserves one nonoverlapping request per physical replica.
            # Its resulting outputs are diagnostics and will never replace the frozen V10 reference.
        for row in rows:
            old=reference[row['dataset'],row['index']]
            assert old['rank']==row['index']%6 and old['prompt_token_ids']==row['prompt_token_ids']
            assert old['request']==payload(MODEL,row)
            assert old['checkpoint_sha256']==spec['checkpoint_files']['model.safetensors']['sha256']
        policy=('One predeclared full1501case '+kind+'. Same original frozen token inputs, QAT weights, '
            'physical rank index%6, T0/seed42, natural512/1024/128 output caps and host-only grader. '
            'Candidate uses witnessed current MTP2/P32768/CG640/mem97/watermark.03/M32/local2D/q5; '
            'native A/A preserves original reference-mode serial-per-replica generation and native serving '
            'configuration. Fresh A/A outputs are diagnostics, never a lower replacement reference. '
            'Original numerical/finite/semantic and joint composition checks remain; APC is required. '
            'No individual-token identity requirement or cross-benchmark score pooling. Candidate must '
            'score at least1088GSM/115HumanEval/18retrieval under frozen_benchmark_nonregression_v2, '
            'while original paired population uncertainty and serving variation remain separately reported. '
            'No ADK workspaces or actor execution; fully frozen payloads bypass compaction, so the fresh14K '
            'state is metadata-only here. One1800s exclusive0-5job,26CPU/208GiBqueue; actual Docker limits '
            'remain the chosen template and fit that reservation.24GiBdisk admission/8GiBoutput budget. '
            'No retry-until-pass, changed reference, automatic successor, quality promotion, ADK task-accuracy '
            'claim, sustained600s MFU or equivalent-quality whole-job time/energy claim.')
        spec.update(prepared=str(target),records=str(BASE/('runs_'+name)),quality=quality,user_policy=policy,
            measurement_seconds=600,warmup_seconds=0,refill_tasks=False,replicated_lanes=False,kernel_profile=False)
        spec['prospective_quality_diagnostic_reference']=dict(path=baseline['reference'],sha256=baseline['reference_sha256'],
            minimum_correct_scores=scores,replace_reference=False,native_AA_role='serving variation diagnostic only')
        shutil.copytree(target,prep/'prepared_sources');write(prep/'run_spec.json',spec)
        write(prep/'preparation_v692.json',dict(passed=True,configuration_exact_inverse_except_namespace=True,
            frozen_examples=1501,kind=kind,reference_scores=scores,original_reference_sha256=baseline['reference_sha256'],
            protocol=PROTOCOL if kind=='current_best_MTP2_candidate' else 'original_native_reference_mode_diagnostic',
            CPU_bridge_tests=read(cpu/'worker/completion.json'),CPU_receipt_sha256=sha(cpu/'receipt.json'),
            original_model_payloads_routing_caps_checkpoint_unchanged=True,
            MTP2_native_input_and_joint_validation_required_at_worker_prelaunch=True,
            APC_actual_readback_required=True,quality_qualified=False,source_control=str(current/'closed_audit_v502_cache.json'),
            source_control_sha256=sha(current/'closed_audit_v502_cache.json'),fresh_compaction_state_unused_by_functional_campaign=True))
        (prep/'README.md').write_text('# '+kind+' full frozen-corpus qualification preparation\n\n'+policy+'\n')
        paths=[Path(__file__),entry,HERE/'quality_MTP2_nonregression_v680/prospective_protocol_v680.json',
            HERE/'quality_benchmark_nonregression_v631/user_decision.json',initial,Path(baseline['requests']),
            HERE/'frozen_quality_inputs_v697/verified_paths.json',prior/'run_spec.json',
            Path(baseline['reference']),cpu/'job.json',cpu/'receipt.json',cpu/'worker/completion.json',
            *[path for path in prep.rglob('*') if path.is_file()]]
        job=deepcopy(inherited_job)
        job.update(label=('adk-e2b-qat-native-AA-full-quality-20261020-v693' if kind=='native_AA_diagnostic'
                          else 'adk-e2b-qat-MTP2-current-full-quality-v2-20261020-v692'),
            timeout_seconds=1800,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--spec',str(prep/'run_spec.json'),'--output','{output}'],
            source_sha256={**inherited_job['source_sha256'],**cpu_job['source_sha256'],**{str(path):sha(path) for path in paths}},decision=policy)
        validate(job);write(prep/'job.json',job)
        print(json.dumps(dict(prepared=name,source_pins=len(job['source_sha256']),GPU_enqueued=False)))
