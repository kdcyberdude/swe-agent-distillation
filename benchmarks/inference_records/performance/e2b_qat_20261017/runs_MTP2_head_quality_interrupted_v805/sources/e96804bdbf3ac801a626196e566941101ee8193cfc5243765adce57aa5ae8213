"""Prepare, but do not enqueue, the single native FP32-head/MTP2 full qualification."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CODE = ROOT/'benchmarks/training_perf'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')
NAME = 'quality_MTP2_head_FP32_mem96_v801'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (1536*2**20,1536*2**20)); signal.alarm(45)
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    from inference_adk_qat_head_startup import OVERRIDES
    from inference_adk_qat_mtp2_head_quality import invert_config, WORKER
    baseline = HERE/'quality_MTP2_native_control_v692'
    prep = HERE/NAME; prep.mkdir()
    runtime = ART/('prepared_'+NAME); runtime.mkdir()
    target = runtime/'prepared'; target.mkdir()
    spec = read(baseline/'run_spec.json')
    for name, digest in spec['prepared_sources_sha256'].items():
        source = baseline/'prepared_sources'/name
        assert sha(source) == digest
        destination = target/name; destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, destination)
    before = read(target/'run-config.json'); config = deepcopy(before)
    state = runtime/'compaction_state'; state.mkdir()
    initial = HERE/'host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    shutil.copyfile(initial, state/'state.json')
    config.update(gpu_memory_utilization=.96, port=22601, compaction_state_dir=str(state))
    flags = config['vllm_extra_args']
    assert '--hf-overrides' not in flags
    flags[flags.index('--worker-extension-cls')+1] = WORKER
    flags.extend(['--hf-overrides',json.dumps(OVERRIDES)])
    assert invert_config(config, before) == before
    (target/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
    for name in ('inference_adk_qat_head_startup.py','inference_adk_qat_head_startup_worker.py'):
        shutil.copyfile(CODE/name, target/name)
        spec['prepared_sources_sha256'][name] = sha(target/name)
    spec['prepared_sources_sha256']['run-config.json'] = sha(target/'run-config.json')
    protocol = HERE/'quality_MTP2_head_FP32_v767/prospective_protocol_v779.json'
    decision = ('One predeclared full1501 frozen candidate: native root+text_config target FP32-output '
        'head, unchanged BF16 body/weights/draft, MTP2 standard verification/M32/local2D/q5/APC and '
        'production B128/P32768/CG640/TP1PP1DP6API6. Memory97->96 is a second explicit scheduling/KV '
        'change for desktop startup margin; no causal attribution solely to precision. Exact692 config '
        'inverse except those changes, observer and namespaces; original requests/index%6/T0seed42/'
        '512/1024/128 caps/grader/reference and GSM1088/HE115/retrieval18 floors unchanged. '
        'Require CPU controls, original numeric and both-architecture actual FP32-head/MTP2 witnesses, '
        'source checkpoint, fresh admission and all6 actual constructor readbacks before functional '
        'requests. APC actual all6 independently sampled. One1800s/26CPU208GiB queue job, Docker200GiB, '
        '24GiB free disk/8GiB output bound; GPU6 and unrelated services excluded. Retain failures, no '
        'retry-until-pass or changed reference. Whole-controller board energy is descriptive without '
        'an equivalent-quality paired control. Finite-corpus uncertainty stays separate. No production '
        'large-head-geometry numerical, ADK quality, sustained600/all10minute>50 MFU or energy promotion.')
    spec.update(prepared=str(target), records=str(HERE.parent/('runs_'+NAME)), user_policy=decision,
        head_quality_baseline=dict(spec=str(baseline/'run_spec.json'),spec_sha256=sha(baseline/'run_spec.json'),
                                   config=str(baseline/'prepared_sources/run-config.json')),
        head_qualification={key:dict(path=str(path),sha256=sha(path)) for key,path in {
            'joint':HERE/'head_FP32_native_MTP2_v791/joint_qualification_v797.json',
            'numerical':HERE/'head_precision_operation_v747/independent_head_audit_v756.json'}.items()})
    assert spec['compile_cache']['directory'] == str(ART/'compiler_seed_recovered_v17')
    shutil.copytree(target, prep/'prepared_sources'); write(prep/'run_spec.json', spec)
    (prep/'README.md').write_text('# FP32 target head / native MTP2 / memory96 qualification\n\n'+decision+'\n')
    write(prep/'derivation.json',dict(prepared_only=True,GPU_admitted=False,
        exact_configuration_inverse_except_declared_changes=True, source_template=str(baseline),
        source_template_sha256=sha(baseline/'run_spec.json'),protocol=str(protocol),protocol_sha256=sha(protocol),
        original_quality_and_request_contract_unchanged=True, attempts=1, MFU_goal_percent=50,
        head_weight_storage_alias_required=False, minimum_free_disk_GiB=24, output_budget_GiB=8,
        serving_port=22601, CPU_controls_required=8, quality_qualified=False))
    paths=[Path(__file__),protocol,HERE/'head_FP32_native_MTP2_v791/next_decision_v800.json',
        *[CODE/name for name in ('inference_adk_qat_head_startup.py','inference_adk_qat_head_startup_worker.py',
            'inference_adk_qat_mtp2_head_quality.py','test_inference_adk_qat_mtp2_head_quality.py',
            'inference_adk_quality_energy.py','energy.py')],
        *[Path(item['path']) for item in spec['head_qualification'].values()],
        *[path for path in prep.rglob('*') if path.is_file()]]
    pins={**read(baseline/'job.json')['source_sha256'],**{str(path):sha(path) for path in paths}}
    cpu=read(HERE/'head_FP32_native_MTP2_v791/CPU_job.json')
    cpu.update(label='adk-e2b-qat-MTP2-head-FP32-quality-CPU-20261020-v801',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'test_inference_adk_qat_mtp2_head_quality.py'),
                 '--output','{output}'],source_sha256=pins,
        decision='Eight CPU source/constructor-forwarding/errors/result/config-inversion/all6-readback and '
        'original native MTP2/input/full frozen cohort validation controls. No CUDA/model construction. '
        '1CPU/3GiB/120s; full-quality GPU job remains unsubmitted until pass and byte-verified checkpoint.')
    validate(cpu); write(prep/'CPU_job.json',cpu)
    job=read(baseline/'job.json')
    job.update(label='adk-e2b-qat-MTP2-head-FP32-mem96-full-quality-20261020-v801',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_mtp2_head_quality.py'),
                 '--spec',str(prep/'run_spec.json'),'--output','{output}'],source_sha256=pins,decision=decision)
    validate(job);write(prep/'job.pending.json',job)
    print(json.dumps(dict(prepared=NAME,source_pins=len(pins),GPU_admitted=False,CPU_job=str(prep/'CPU_job.json'))))
