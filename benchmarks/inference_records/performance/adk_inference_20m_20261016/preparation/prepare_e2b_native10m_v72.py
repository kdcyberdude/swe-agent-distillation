"""Prepare the requested fresh native600s campaign without changing its policy."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
LABEL='adk-e2b-32k-native10m-20261017-v72'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only preparation')
    source=ROOT/'benchmarks/training_perf/research/inference_adk_e2b_vllm030_20261016_v2.json'
    original=json.loads(source.read_text());spec=copy.deepcopy(original)
    spec['overrides'].update(minutes=10,port=18570)
    spec['contract']=original['contract'].replace('20minute actual','10minute actual').replace('1200s clock','600s clock')
    spec['scope']='Fresh original-policy native10minute ADK measurement. Prior API functional failures remain unresolved and binding; this measurement does not promote quality or qualify any Mirage candidate. Original serving policy and actor sampling/task order are preserved. Different trajectories cannot establish causal kernel gain.'
    bundle=ART/'e2b_native10m_candidate_v72';proof=ART/'e2b_native10m_preparation_v72'
    prep=REC/'preparation/e2b_native10m_v72'
    if bundle.exists() or proof.exists() or prep.exists():raise ValueError('New immutable campaign attempt required')
    bundle.mkdir();proof.mkdir();(proof/'tmp').mkdir()
    prepared=Path(spec['prepared'])
    for name,digest in spec['prepared_sources_sha256'].items():
        if sha(prepared/name)!=digest:raise ValueError('Original actor/runner source changed: '+name)
    for field in ('image_prepare_completion','hardware_probe_completion'):
        if sha(spec[field])!=spec[field+'_sha256']:raise ValueError('Original image/counter admission changed')
    image=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()
    if image!=spec['image_id']:raise ValueError('Original image changed')
    sys.path.insert(0,str(prepared))
    code=importlib.util.spec_from_file_location('native_frozen_10m_preflight',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(code);code.loader.exec_module(benchmark)
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    assert config['prebuilt_serving_image']
    assert (config['model'],config['agent_profile'],config['minutes'],config['context_length'],config['compaction_tokens'],config['max_tool_calls'],config['max_turns'],config['competition_settings'])==('gemma-4-E2B-it','mini-swe',10,32768,24576,200,800,False)
    prior_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-native20m-vllm030-20261016-v2/worker'
    location=json.loads((prior_job/'campaign_location.json').read_text());prior_config=json.loads((Path(location['directory'])/'config.json').read_text())
    ignored={'minutes','port','serving_image_id'}
    actual={key:value for key,value in config.items() if key not in ignored}
    expected={key:value for key,value in prior_config.items() if key not in ignored}
    if actual!=expected:raise ValueError('Original API/actor policy differs: '+str(sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))))
    selected=json.loads((prepared/'selected-tasks.json').read_text())
    assert sha(ROOT/'data/tasks.jsonl')==selected['tasks_sha256']
    tests=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',str(proof/'pytest'),str(ROOT/'benchmarks/training_perf/test_inference_adk_campaign_10m.py')]
    result=subprocess.run(tests,capture_output=True,text=True,timeout=45,env=dict(os.environ,TMPDIR=str(proof/'tmp')))
    write(proof/'tests.json',dict(command=tests,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));result.check_returncode()
    # The same frozen command builder proves unchanged policy/routing before
    # GPU admission; constructing argv launches no server or model.
    docker=benchmark.docker_command(config,prepared,proof/'dry-run','CPU-only-no-container')
    write(proof/'configuration.json',dict(passed=True,normalized=config,changed_fields=['minutes','port'],
        reference_spec_sha256=sha(source),original_policy_exact=True,selected_tasks=len(selected['selected']),
        docker_argv_sha256=hashlib.sha256(json.dumps(docker).encode()).hexdigest(),
        CUDA_calls=0,model_startups=0,full_quality=False))
    path=bundle/'spec.json';write(path,spec)
    prep.mkdir()
    local_spec=prep/'spec.json';local_spec.write_bytes(path.read_bytes())
    for name in ('tests.json','configuration.json'):(prep/name).write_bytes((proof/name).read_bytes())
    entry=ROOT/'benchmarks/training_perf/inference_adk_campaign_10m.py'
    observer=ROOT/'benchmarks/training_perf/inference_adk_metrics_10m.py'
    files=[Path(__file__),source,local_spec,entry,observer,ROOT/'benchmarks/training_perf/inference_bench.py',ROOT/'benchmarks/serve_model.py',ROOT/'benchmarks/training_perf/test_inference_adk_campaign_10m.py',prep/'tests.json',prep/'configuration.json']
    # External prepared sources are transitively pinned by this local spec
    # and rehashed by the actual native controller before model startup.
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--spec',str(local_spec),'--output','{output}']
    job=dict(label=LABEL,kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=2300,command=command,
        source_sha256={str(p):sha(p) for p in files},
        decision='Requested fresh native10minute baseline after original20minute source window was only retrospectively sliced. Original frozen ADK Mini-SWE129 task order, actor sampling.2/.95/max16384/thinking4096/seedNone, checkpoint BF16/BF16KV, DP6TP1PP1 native API serving policy exactly preserved; change only20->10minutes and unused port18570. 32768 combinedcontext/24576compaction/200tools/800turns/no-competition. All six GPUs0-5 exclusive, GPU6excluded. All original source/image/hardware-admission hashes and normalized API/actor configuration checked; two CPU controller regressions first. Real600seconds starts after readiness/counter samples; includes tools/setup/grading/orchestration and all ten minute windows. Collect usefulMFU, DRAM/PCIe, board power/energy, prefill/decode, actual contexts and raw trajectories/patches/grades. Full quality remains unqualified due retained nativeAPI failures; no numerical/quality threshold is relaxed and this cannot promote a Mirage gain. No old derived600s window is represented as this fresh launch. Existing exact600s slices cannot prove a fresh10minute actor deadline. Queue22CPU195GiB2300s startup+600s+boundedcleanup, no competing GPU experiment. No automatic GPU successor.')
    write(prep/'job.json',job)
    print(json.dumps(dict(prepared=True,label=LABEL,spec_sha256=sha(path),CPU_cases=2,model_startups=0,quality_qualified=False,admitted=False)))


if __name__=='__main__':main()
