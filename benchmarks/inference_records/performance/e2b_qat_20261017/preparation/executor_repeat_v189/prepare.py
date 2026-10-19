"""Freeze one native mp repeat on the4090, keeping the original failed comparison."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
PRIOR=HERE.parent/'executor_native_v188'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_executor_repeat_v189')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    with p.open('x') as s:s.write(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':
    cpu=json.loads((HERE/'CPU_regression.json').read_text());assert cpu['exit_code']==0 and '12 passed' in cpu['stdout']
    assert all(sha(Path(p))==h for p,h in cpu['source_sha256'].items())
    old=json.loads((PRIOR/'sm89_spec.json').read_text())
    result=json.loads((Path(old['work'])/'results/results.json').read_text())
    assert result['emitted_ID_and_stop_equality']==[True,True,True,True,False]
    RUNTIME.mkdir(exist_ok=False);reference=RUNTIME/'reference';reference.mkdir()
    baseline=HERE/'baseline_mp.json';shutil.copyfile(Path(old['work'])/'results/mp/phase.json',baseline)
    shutil.copyfile(baseline,reference/'baseline.json')
    settings=json.loads((PRIOR/'witness.json').read_text());settings['baseline_sha256']=sha(baseline)
    write(HERE/'witness.json',settings);write(reference/'witness.json',settings)
    contract=dict(reason='4090 mp/uni greedy cases match, sampled128 differs at token20; independent earlier uni witness exactly matches the new uni response. Need native mp/mp repeat before attributing stochastic/rounding variation to launch policy.',
        cost='GPU2 UUID only,4 CPU/22GiB Docker/24GiB queue RAM, one fresh mp phase175s;380s operation/420s whole-job bound. No network/GPU6.',
        gate='Retain original mp response bytes; compare identical actual checkpoint/config/graph/async/input/device/backend and all five output/stop cases. Diagnostic completion does not assert quality or promote uni.',
        cheaper_evidence='Existing retained responses were compared first. They do not contain an independent repeated mp engine on this architecture.')
    write(HERE/'prospective_contract.json',contract)
    pins=dict(old['source_sha256'])
    additions=[Path(__file__),HERE/'CPU_regression.json',HERE/'prospective_contract.json',baseline,HERE/'witness.json',
        ROOT/'benchmarks/training_perf/inference_adk_qat_executor_repeat.py',ROOT/'benchmarks/training_perf/test_inference_adk_qat_executor_repeat.py',
        reference/'witness.json',reference/'baseline.json']
    pins.update({str(p):sha(p) for p in additions})
    spec=dict(old,reference=str(reference),work=str(RUNTIME/'work_sm89'),container='gemma-qat-executor-repeat-sm89-v189',source_sha256=pins)
    sp=HERE/'sm89_spec.json';write(sp,spec)
    job=json.loads((PRIOR/'sm89_job.json').read_text());job.update(label='adk-e2b-qat-executor-repeat-sm89-20261018-v189',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_executor_repeat.py'),'--spec',str(sp),'--output','{output}'],
        source_sha256={**{p:h for p,h in pins.items() if Path(p).is_relative_to(ROOT)},str(sp):sha(sp)},decision=contract['reason']+' '+contract['cost']+' '+contract['gate'])
    write(HERE/'sm89_job.json',job);print(job['label'])
