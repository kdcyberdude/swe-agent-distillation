"""Extend existing native graph coverage while preserving the V120 recipe."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149'
ARTIFACT=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    prior=BASE/'preparation/spec_mmap_local2d_setup8_b128_w240_m120_v120'
    spec,job=[json.loads((prior/name).read_text()) for name in ['run_spec.json','job.json']]
    observer=ROOT/'benchmarks/training_perf/inference_adk_qat_spec_scheduler.py'
    assert all(Path(p)==observer or sha(p)==digest for p,digest in job['source_sha256'].items())
    proof_dir=BASE/'runs_graph640_native_CPU_v148'
    assert json.loads((proof_dir/'receipt.json').read_text())['exit_code']==0
    proof=json.loads((proof_dir/'worker/completion.json').read_text())
    assert proof['passed'] and proof['native_CLI_parsed'] and not proof['GPU_initialized']
    compilation=proof['compilation_config'];assert compilation['max_cudagraph_capture_size']==640
    assert proof['preserved_control_sizes']==57 and proof['additional_sizes']==[520,560,600,640]
    PREP.mkdir(exist_ok=False);ARTIFACT.mkdir(exist_ok=False)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=ARTIFACT/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    shutil.copyfile(observer,ARTIFACT/observer.name)
    config=json.loads((ARTIFACT/'run-config.json').read_text());before=json.loads(json.dumps(config));config['port']=20749
    flags=config['vllm_extra_args'];assert '--compilation-config' not in flags
    assert json.loads(flags[flags.index('--speculative-config')+1])==dict(method='ngram_gpu',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5)
    flags+=['--compilation-config',json.dumps(compilation)]
    assert config['workspace_setup_slots']==8 and config['minutes']==6
    assert flags[flags.index('--max-num-seqs')+1]=='128' and flags[flags.index('--max-num-batched-tokens')+1]=='8192'
    assert {k for k in config if config[k]!=before[k]}=={'port','vllm_extra_args'}
    write(ARTIFACT/'run-config.json',config)
    spec.update(prepared=str(ARTIFACT),records=str(BASE/'runs_spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149'),
        prepared_sources_sha256={name:sha(ARTIFACT/name) for name in spec['prepared_sources_sha256']},
        user_policy='Original QAT/BF16/32K/adaptive compaction16K, rank-grouped B128x6/API6/P8192/setup8, native GPU-ngram4/V1 and local2D/global-native. Preserve all57 actual control graph sizes and add520/560/600/640. No model, sampling, attention, arithmetic, cache format or task changes. Current observer only generalizes one/four-draft guard/header; four-draft committed-position arithmetic is unchanged and CPU-tested. No sustained MFU or quality qualification.')
    write(PREP/'run_spec.json',spec)
    decision=dict(reason='The V120 scheduled-size audit finds366/419 decode-like steps above512 onGPU2/3. Native source and CLI support explicit graph sizes; preserve the full57-size control union and add only520/560/600/640 to cover128x(1+4) target tokens. A max-only override would discard native default uniform-decode additions. CPU CLI/schema proof cannot validate actual captures, memory, trajectories or throughput, so a short full ADK screen is necessary.',
        cost='GPUs0-5 exclusive, GPU6 excluded;24CPU/188GiB container/208GiB queue;240s warm-up +120s measured,1200s outer. Respect other live/queued owners; weights remain read-only and no model download.',
        checks=['All source pins, six ngram_gpu4 mmap headers and actual native graph config/capture ceiling640','Useful MFU excludes padding/rejected/cached/cancelled work; both one-minute windows','Prefill/sampled/completed output, board watts/energy, DRAM/PCIe and actual context occupancy','Compaction summaries/ceiling/task errors and source-pinned original sampling','No600s follow-up unless this short candidate warrants it; no task accuracy or50% claim'])
    write(PREP/'admission_decision.json',decision)
    for name in spec['prepared_sources_sha256']:
        target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ARTIFACT/name,target)
    paths=[Path(p) for p in job['source_sha256']]+[Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json']
    paths += [p for p in proof_dir.rglob('*') if p.is_file()]
    paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-spec4-graph640-mmap-local2d-setup8-b128-w240-m120-20261018-v149',
        source_sha256={str(p):sha(p) for p in paths},decision=decision['reason']+' '+decision['cost'])
    job['command'][job['command'].index('--spec')+1]=str(PREP/'run_spec.json');write(PREP/'job.json',job)
    print(PREP/'job.json')


if __name__=='__main__':main()
