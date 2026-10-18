"""Freeze the first one-draft ADK screen after independent native accounting."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/spec1_mmap_local2d_setup8_b128_w240_m120_v132'
ARTIFACT=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec1_mmap_local2d_setup8_b128_w240_m120_v132')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    prior=BASE/'preparation/spec_mmap_local2d_setup8_b128_w240_m120_v120'
    spec,job=[json.loads((prior/name).read_text()) for name in ['run_spec.json','job.json']]
    witness=BASE/'runs_spec1_positions_witness_v130/closed_audit.json'
    proof=json.loads(witness.read_text())
    assert proof['passed'] and proof['native_draft_tokens']==1
    assert proof['reconciliation']['original_cache_and_emitted_tokens_independently_reconciled']
    observer=ROOT/'benchmarks/training_perf/inference_adk_qat_spec_scheduler.py'
    assert all(Path(p)==observer or sha(p)==digest for p,digest in job['source_sha256'].items())
    PREP.mkdir(exist_ok=False);ARTIFACT.mkdir(exist_ok=False)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=ARTIFACT/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    shutil.copyfile(observer,ARTIFACT/observer.name)
    config=json.loads((ARTIFACT/'run-config.json').read_text());config['port']=20732
    flags=config['vllm_extra_args'];i=flags.index('--speculative-config')+1;draft=json.loads(flags[i])
    assert draft==dict(method='ngram_gpu',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5)
    draft['num_speculative_tokens']=1;flags[i]=json.dumps(draft)
    assert config['workspace_setup_slots']==8 and config['minutes']==6
    assert '--profiler-config' not in flags and flags[flags.index('--max-num-seqs')+1]=='128'
    assert flags[flags.index('--max-num-batched-tokens')+1]=='8192'
    write(ARTIFACT/'run-config.json',config)
    spec.update(prepared=str(ARTIFACT),records=str(BASE/'runs_spec1_mmap_local2d_setup8_b128_w240_m120_v132'),
        prepared_sources_sha256={name:sha(ARTIFACT/name) for name in spec['prepared_sources_sha256']},
        user_policy='Original competition QAT weights, BF16 activations/KV,32K combined ceiling and persistent adaptive compaction (currently16K). Six TP1/PP1 replicas, B128 per GPU, API6/P8192, setup8, original rank-grouped actor lanes and sampling/tools. Native GPU-ngram one draft instead of four, same V1 fallback and committed-position mmap ledger. No new arithmetic/attention/precision feature; no quality or sustained MFU claim.')
    write(PREP/'run_spec.json',spec)
    decision=dict(reason='V130 native witness passes four cold/cached requests and exact emitted/cache/useful-FLOP reconciliation after48 CPU checks. V120 four-draft counters accept656102 of2651824 draft tokens. Test whether a two-query verification group reduces discarded work at B128. A four-call eager witness and operation gate cannot predict real HTTP/CUDAgraph throughput; a short full-ADK screen is needed.',
        cost='All GPUs0-5 exclusive, GPU6 excluded;24CPU/188GiB container/208GiB queue,240warm+120measured,1200s outer. Other live/queued owners retain priority. No new model download.',
        checks=['Source pins and six ngram_gpu1 mmap headers','Native V1/async and original BF16/INT4 QAT settings','Useful work excludes rejected drafts, unused stop tails, padding, cached and cancelled work','MFU/prefill/sampled/completed-output, power/energy, DRAM/PCIe, actual context occupancy','Native acceptance, host/setup pressure, summaries/errors; stop slower candidate before600s'])
    write(PREP/'admission_decision.json',decision)
    for name in spec['prepared_sources_sha256']:
        target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ARTIFACT/name,target)
    paths=[Path(p) for p in job['source_sha256']]+[Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json',witness]
    paths += [p for p in (BASE/'preparation/spec1_positions_witness_v130').iterdir() if p.is_file()]
    paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-spec1-mmap-local2d-setup8-b128-w240-m120-20261018-v132',source_sha256={str(p):sha(p) for p in paths},decision=decision['reason']+' '+decision['cost'])
    job['command'][job['command'].index('--spec')+1]=str(PREP/'run_spec.json');write(PREP/'job.json',job)
    print(PREP/'job.json')


if __name__=='__main__':main()
