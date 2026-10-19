"""Prepare a loaded100-step trace only after a valid unprofiled uni screen."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
PRIOR=HERE.parent/'native_uni_after_firmware_v190'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_uni_profile_v193')
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
    with p.open('x') as s:s.write(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':
    proof=PRIOR/'closed_audit.json';audit=read(proof);native=read(HERE.parent/'native_after_firmware_v182/closed_audit.json')
    lower=audit['metrics']['observed_step_MFU_pct_lower']
    if not audit['valid_short_screen'] or not native['metrics']['observed_step_MFU_pct_lower']*.95<=lower<50:
        raise ValueError('Require a valid uni screen near or above the unchanged native control, below the50% goal')
    job=read(PRIOR/'job.json');assert all(sha(Path(p))==h for p,h in job['source_sha256'].items())
    RUNTIME.mkdir(exist_ok=False);prepared=RUNTIME/'prepared';shutil.copytree(PRIOR/'prepared_sources',prepared)
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(PRIOR/'compaction_state_initial.json',state/'state.json');shutil.copyfile(PRIOR/'compaction_state_initial.json',HERE/'compaction_state_initial.json')
    config_path=prepared/'run-config.json';config=read(config_path);config['port']=20893;config['compaction_state_dir']=str(state)
    profile=dict(profiler='torch',torch_profiler_dir='/kaggle/working/kernel_profile',ignore_frontend=True,
        torch_profiler_with_stack=False,torch_profiler_record_shapes=True,detailed_trace_annotation=True,
        max_iterations=100,delay_iterations=5)
    assert '--profiler-config' not in config['vllm_extra_args'];config['vllm_extra_args']+=['--profiler-config',json.dumps(profile)]
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    spec=read(PRIOR/'run_spec.json');spec.update(prepared=str(prepared),records=str(BASE/'runs_native_uni_profile_v193'),kernel_profile=True)
    spec['prepared_sources_sha256']['run-config.json']=sha(config_path)
    spec['user_policy']='Match valid V190 uni/nativeV2/QAT/BF16/non-spec/local2D DP6/API6/B128/P8192/setup8,24CPU/188GiB,original actors/sampling/tools,32K and the same initial16K compaction-state bytes,480s warmup+120s observation. Add only existing native Torch profiler configuration, delayed until45s into measurement, capped100 iterations plus5 delayed iterations, and fresh namespace/APIport. Profiled throughput is diagnostic; no speedup, quality or sustained milestone is inferred.'
    write(HERE/'run_spec.json',spec);shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(reason='A valid unprofiled uni screen remains below50% and is not materially slower than native control. Old V40 GPU traces predate mmap observation, corrected long warmup and the executor change; Python wait samples do not separate GPU kernels, copies and host launch gaps.',
        cost='Exclusive GPUs0–5,24 CPU/4 math threads,188GiB Docker/208GiB queue RAM,480s warmup+120s observation,100 profiled iterations/GPU,1800s whole-job bound. No GPU6.',
        cheaper_evidence='Reuse the completed unprofiled control and current valid uni screen. Existing operation and CPU gates remain unchanged; one loaded trace is needed to choose the next optimization from the actual code path.',
        limits='Profiler overhead included. Preserve all raw traces/source pins/failures; do not substitute this trace for unprofiled MFU or task-quality evidence.',scope=spec['user_policy']))
    job['label']='adk-e2b-qat-native-uni-profile100-setup8-b128-w480-m120-20261018-v193'
    job['command']=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(HERE/'run_spec.json'),'--output','{output}']
    added=[Path(__file__),proof,HERE/'run_spec.json',HERE/'admission_decision.json',HERE/'compaction_state_initial.json',*sorted((HERE/'prepared_sources').rglob('*'))]
    job['source_sha256'].update({str(p):sha(p) for p in added if p.is_file()});job['decision']=spec['user_policy']
    write(HERE/'job.json',job);print(job['label'],len(job['source_sha256']))
