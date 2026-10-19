"""Freeze mp/uni native equality witnesses before any full DP6 executor screen."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
SCRIPTS=ROOT/'benchmarks/training_perf'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_executor_native_v188')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    regression=json.loads((HERE/'CPU_regression_v2.json').read_text())
    assert regression['exit_code']==0 and '14 passed' in regression['stdout']
    assert all(sha(Path(p))==s for p,s in regression['source_sha256'].items())
    profile=HERE.parent/'owned_cpu_profile_v187/completion.json'
    assert json.loads(profile.read_text())['successes']==4
    prompt=HERE.parent/'GPU_ngram_compatibility_v86/prompt.json'
    original=json.loads((prompt.parent/'spec.json').read_text());assert sha(prompt)==original['requests_sha256']
    RUNTIME.mkdir(exist_ok=False);capture=RUNTIME/'input';capture.mkdir();reference=RUNTIME/'reference';reference.mkdir()
    shutil.copyfile(prompt,capture/'prompt.json')
    settings=dict(requests_file='prompt.json',requests_sha256=sha(prompt),input_source=str(prompt),
        input_policy='Original actor prompt IDs only; no previous answer or verifier data.')
    write(reference/'witness.json',settings);write(HERE/'witness.json',settings)
    contract=dict(reason='Owned native-engine/worker profiles spend most active Python samples in shared-memory waits/sched_yield. Pinned UniProcExecutor supports async scheduling and removes this queue for TP1. No prior cohort executor experiment found.',
        gate='Separate fresh mp/uni engines per architecture; same nativeV2/QAT/BF16/local2D, input, cache reset, seed42 and greedy128/1/2/17 plus cached sampled128 cases. Require actual backend/config identity and emitted token/stop equality.',
        cost='Two single-GPU jobs: GPU0 orGPU2 by UUID,4 CPU/22GiB Docker/24GiB queue RAM;380s operation/420s whole job,175s per phase; no network or GPU6.',
        cheaper_evidence='Fourteen CPU contract tests pass; no arithmetic helper changes, so unchanged operation numeric gates are reused. CPU/source inspection cannot establish GPU launch/output compatibility.',
        limitation='Model equality witness only; no DP6/HTTP/tools, task-quality or MFU qualification. Do not promote on five matched outputs.')
    write(HERE/'prospective_contract.json',contract)
    names=['inference_adk_qat_executor_witness.py','inference_adk_qat_prefill_model_witness.py',
        'inference_adk_qat_attention_probe.py','inference_adk_qat_spec_compatibility.py','inference_adk_qat_local2d.py','gpu_queue.py',
        'test_inference_adk_qat_executor_witness.py','test_inference_adk_qat_prefill_model_witness.py']
    paths=[SCRIPTS/name for name in names]+[Path(__file__),HERE/'CPU_regression_v2.json',
        HERE/'prospective_contract.json',HERE/'witness.json',profile,HERE.parent/'owned_cpu_profile_v187/receipts.json',
        HERE.parent/'owned_cpu_profile_v187/2_227782.json',HERE.parent/'owned_cpu_profile_v187/3_227303.json',prompt,
        prompt.parent/'selection_receipt.json',reference/'witness.json',capture/'prompt.json']
    pins={str(p):sha(p) for p in paths}
    for arch,gpu in [('sm120',0),('sm89',2)]:
        spec=dict(gpu=gpu,model=original['model'],capture=str(capture),reference=str(reference),
            work=str(RUNTIME/('work_'+arch)),container='gemma-qat-executor-'+arch+'-v188',source_sha256=pins)
        sp=HERE/(arch+'_spec.json');write(sp,spec)
        job=dict(label='adk-e2b-qat-executor-native-'+arch+'-20261018-v188',kind='diagnostic',gpus=[gpu],cpu_threads=4,
            worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(SCRIPTS/names[0]),'--spec',str(sp),'--output','{output}'],
            source_sha256={**{p:h for p,h in pins.items() if Path(p).is_relative_to(ROOT)},str(sp):sha(sp)},decision=contract['reason']+' '+contract['cost']+' '+contract['limitation'])
        write(HERE/(arch+'_job.json'),job);print(job['label'])
