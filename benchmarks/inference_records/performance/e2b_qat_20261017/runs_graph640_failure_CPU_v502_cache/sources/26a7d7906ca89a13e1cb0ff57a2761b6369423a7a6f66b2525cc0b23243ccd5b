"""Freeze a bounded DP6 uni-executor screen after native compatibility controls."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
CONTROL=HERE.parent/'native_after_firmware_v182'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_uni_after_firmware_v190')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
    with p.open('x') as s:s.write(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':
    proofs=[]
    for name in ('runs_executor_native_sm120_v188','runs_executor_native_sm89_v188','runs_executor_repeat_sm89_v189'):
        directory=BASE/name;manifest=read(directory/'retention_manifest.json')
        assert all((directory/p).stat().st_size==r['bytes'] and sha(directory/p)==r['sha256'] for p,r in manifest['files'].items())
        proofs.extend([directory/'closed_audit.json',directory/'retention_manifest.json',directory/'results/results.json'])
    sm120=read(proofs[0]);sm89=read(proofs[3]);repeat=read(proofs[6])
    assert sm120['emitted_ID_and_stop_equality']==[True]*5
    assert sm89['emitted_ID_and_stop_equality']==[True,True,True,True,False] and not sm89['passed']
    assert repeat['native_repeat_exact'] is False and repeat['emitted_ID_and_stop_equality']==[True,True,True,True,False]
    assert repeat['variation']['repeated_mp_vs_uni_sampled_equal'] is True
    job=read(CONTROL/'job.json');assert all(sha(Path(p))==h for p,h in job['source_sha256'].items())
    RUNTIME.mkdir(exist_ok=False);prepared=RUNTIME/'prepared';shutil.copytree(CONTROL/'prepared_sources',prepared)
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(CONTROL/'compaction_state_initial.json',state/'state.json');shutil.copyfile(CONTROL/'compaction_state_initial.json',HERE/'compaction_state_initial.json')
    config_path=prepared/'run-config.json';config=read(config_path)
    assert '--distributed-executor-backend' not in config['vllm_extra_args']
    assert config['vllm_extra_args'][config['vllm_extra_args'].index('--worker-extension-cls')+1]=='inference_adk_qat_local2d.Local2DWorkerExtension'
    config['vllm_extra_args']+=['--distributed-executor-backend','uni'];config['port']=20890;config['compaction_state_dir']=str(state)
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    spec=read(CONTROL/'run_spec.json');spec['prepared']=str(prepared);spec['records']=str(BASE/'runs_native_uni_after_firmware_v190');spec['prepared_sources_sha256']['run-config.json']=sha(config_path)
    spec['user_policy']='Match V182 original QAT/BF16/nativeV2/non-spec/local2D,DP6/API6/B128/P8192/setup8,24CPU/188GiB,original actor sampling/tools,32K adaptive compaction and exact initial learned16K state;480s warmup+120s measured. Change only the supported executor backend from defaultmp to explicituni plus namespace/APIport. No M32, arithmetic, precision or quality-budget change; no extra diagnostic hardware guard. This is a bounded unpromoted performance/compatibility screen, not sustained600s or task-quality qualification.'
    write(HERE/'run_spec.json',spec);shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(reason='Owned serving samples show shared-memory waits; uni removes the TP1 engine-worker queue. All5090 cases and4090 greedy cases match. The4090 sampled mismatch is retained as a failed exact witness, but an independent native mp repeat matches uni exactly and differs from the first mp. This establishes native sample variability on that input, not task quality.',
        cost='Exclusive GPUs0–5,24 admitted CPU/4 math threads,188GiB Docker/208GiB queue RAM,480s warmup+120s measurement,1800s whole-job deadline; GPU6 excluded.',
        cheaper_evidence='Fourteen new CPU contract checks and twelve repeat/witness checks pass. Native single-GPU controls cannot measure DP6/HTTP/tool/compaction costs or prove the launch hypothesis. Arithmetic-operation gates are reused because no arithmetic helper changes.',
        quality='Original exact witness remains failed on4090; this follow-up permits only a short performance screen after demonstrated native-repeat instability. No output mismatch is called a quality pass, no nonzero task-loss allowance is adopted, and no promotion occurs without task-quality evidence.',
        scope=spec['user_policy']))
    job['label']='adk-e2b-qat-native-uni-after-firmware-setup8-b128-w480-m120-20261018-v190'
    job['command']=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(HERE/'run_spec.json'),'--output','{output}']
    added=[Path(__file__),HERE/'run_spec.json',HERE/'admission_decision.json',HERE/'compaction_state_initial.json',*proofs,*sorted((HERE/'prepared_sources').rglob('*'))]
    job['source_sha256'].update({str(p):sha(p) for p in added if p.is_file()});job['decision']=spec['user_policy']+' Original4090 exact sampled witness remains failed; native repeat supports diagnostic admission only.'
    write(HERE/'job.json',job);print(job['label'],len(job['source_sha256']))
