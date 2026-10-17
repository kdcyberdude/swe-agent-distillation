"""Bind the exact reproducing native prefix before one original API state probe."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import controller

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PERF=ROOT/'benchmarks/training_perf'
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP=REC/'preparation/mpk_cpu/e2b/api_state_v49'
LABEL='adk-e2b-native-api-state-20261017-v49'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,default=str);stream.write('\n')


def main(admit):
    bundle=ART/'e2b_API_state_candidate_v49';prepared=ART/'e2b32k_API_state_v49';proof=ART/'e2b_API_state_CPU_v49'
    if any(p.exists() for p in (bundle,prepared,proof,PREP)):raise ValueError('New immutable API attempt required')
    proof.mkdir();sources=sorted(p for p in HERE.iterdir() if p.is_file());pins={str(p):sha(p) for p in sources}
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',str(HERE)]
    test=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
    (proof/'stdout.txt').write_text(test.stdout);(proof/'stderr.txt').write_text(test.stderr)
    if test.returncode:raise ValueError('API controller CPU regressions failed')
    baseline=PERF/'research/inference_adk_e2b_api_functional_20261016_v2.json';original=read(baseline)
    native=REC/'e2b_native_previous_copy_v45';closed=native/'closed_audit.json';native_spec=ART/'e2b_native_previous_copy_candidate_v45/spec.json'
    if not read(closed)['passed']:raise ValueError('Independent V45 capture closure required')
    previous=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-offline-batch85-control-native030-20261016-v1/worker/generation/outputs.jsonl'
    actual=native/'generation/outputs.jsonl';left=[json.loads(s) for s in previous.read_text().splitlines()][:9];right=[json.loads(s) for s in actual.read_text().splitlines()]
    if len(right)!=9 or not all(all(a[k]==b[k] for k in ('call','index','actual_prompt_token_ids','token_ids','text','finish_reason')) for a,b in zip(left,right,strict=True)):
        raise ValueError('All nine original prompts/tokens/text/finish records must match')
    bundle.mkdir();prepared.mkdir()
    for name in ('controller.py','run.py'):shutil.copyfile(HERE/name,bundle/name)
    methods=('inference_e2b_native_state.py','inference_e2b_native_identity.py')
    for name in methods:shutil.copyfile(native_spec.parent/name,bundle/name)
    bridge_sources=[previous,actual,closed,native_spec,native/'generation/state/state.json']
    bridge=bundle/'native9_bridge.json';write(bridge,dict(completed=True,exact_original_nine_response_control_reproduced=True,
        model_responses=9,source_sha256={str(p):sha(p) for p in bridge_sources},scope='Independent exact original nine-response comparison plus passed V45 native state/capture closure; no API or full-quality promotion'))
    prior=read(REC/'preparation/e2b_API_state_control_CPU_preparation_v1_UNADMITTED.json')
    for name,digest in original['prepared_sources_sha256'].items():
        source=Path(prior['prepared'])/name
        if sha(source)!=digest:raise ValueError('Original prepared ADK source changed')
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    public=prepared/'original_six_requests.json';shutil.copyfile(prior['public_input'],public)
    keys=('prepared_sources_sha256','image','image_id','image_prepare_completion','image_prepare_completion_sha256','hardware_probe_completion','hardware_probe_completion_sha256','serving_gpu_uuids')
    spec={k:copy.deepcopy(original[k]) for k in keys}
    spec.update(label=LABEL,prepared=str(prepared),overrides=copy.deepcopy(original['overrides']),
        baseline_spec=str(baseline),baseline_spec_sha256=sha(baseline),API_failure=str(REC/'preparation/e2b_api_functional_closed_audit_v2.json'),
        API_failure_sha256=prior['API_failure_sha256'],native_state_control=str(bridge),native_state_control_sha256=sha(bridge),
        native_control_spec=str(native_spec),public_input=str(public),public_input_sha256=sha(public),
        state_bundle=str(bundle),state_sources_sha256={name:sha(bundle/name) for name in methods},
        cache_seed=prior['cache_seed'],cache_manifest_sha256=prior['cache_manifest_sha256'])
    spec['overrides']['port']=20349
    spec['overrides']['vllm_extra_args'] += ['--worker-extension-cls','inference_e2b_native_state.E2BNativeStateProbe']
    path=bundle/'spec.json';write(path,spec)
    context=controller.contract(spec)
    sys.path.insert(0,str(prepared))
    module=importlib.util.spec_from_file_location('native_api49_CPU_benchmark',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark)
    benchmark.IMAGE=spec['image']
    config=benchmark.normalize(read(prepared/'run-config.json')|spec['overrides'],prepared)
    host_python=ROOT/'benchmarks/.venv/bin/python'
    import_cmd=[str(host_python),str(bundle/'controller.py'),'--help']
    imports=subprocess.run(import_cmd,check=True,capture_output=True,text=True,timeout=20,env=dict(os.environ,PYTHONPATH=str(PERF),CUDA_VISIBLE_DEVICES=''))
    write(proof/'actual_runtime_imports.json',dict(passed=True,command=import_cmd,stdout=imports.stdout,stderr=imports.stderr,model_startups=0,CUDA_calls=0))
    command=[]
    class DryRun(Exception):pass
    def inspect(args,current,configure):
        nonlocal command
        configure(benchmark);directory=proof/'dry_run';directory.mkdir()
        command=benchmark.docker_command(config,prepared,directory,'native-api49-CPU-only')
        raise DryRun()
    with patch.object(controller.native,'run',inspect):
        try:controller.run(argparse.Namespace(spec=path,output=proof/'unstarted'),spec)
        except DryRun:pass
    if 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) not in command or 'gemma_swe_inference_job='+LABEL not in command:
        raise ValueError('Explicit original UUID routing and owned cleanup label required')
    actual_image=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()
    if actual_image!=spec['image_id']:raise ValueError('Actual original serving image changed')
    write(proof/'full_contract_dry_run.json',dict(passed=True,CPU_cases=16,original_nine_exact=True,
        actual_image=actual_image,cache_files=len(context[2]['files']),request_count=len(context[0]),command=command,
        model_startups=0,CUDA_calls=0,config=config,numerical_policy_changed=False))
    if pins!={str(p):sha(p) for p in sources}:raise ValueError('Source changed during CPU proof')
    PREP.mkdir(parents=True);shutil.copytree(bundle,PREP/'sources');shutil.copytree(proof,PREP/'CPU',ignore=shutil.ignore_patterns('dry_run'))
    for p in sources:shutil.copyfile(p,PREP/p.name)
    runtime_sources=set();pending=[HERE/'controller.py']
    while pending:
        p=pending.pop()
        if p in runtime_sources:continue
        runtime_sources.add(p)
        for node in ast.walk(ast.parse(p.read_text())):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for name in names:
                candidate=PERF/((name or '').split('.')[0]+'.py')
                if candidate.is_file() and candidate not in runtime_sources:pending.append(candidate)
    outputs=ART/'e2b_API_state_v49/worker'
    entry=PERF/'inference_adk_e2b_native_api_state.py'
    pins=[entry,*runtime_sources,ROOT/'benchmarks/serve_model.py',*bridge_sources]
    pins += [prepared/name for name in original['prepared_sources_sha256']]
    pins += [p for p in PREP.rglob('*') if p.is_file()]
    pins += [bundle/name for name in ('controller.py','run.py','spec.json','native9_bridge.json',*methods)]
    job=dict(label=LABEL,kind='diagnostic',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=700,
        command=[str(host_python),str(entry),'--spec',str(path),'--spec-sha256',sha(path),'--output',str(outputs)],
        source_sha256={str(p):sha(p) for p in pins if p.is_relative_to(ROOT)},decision='Native-only original six-response API state control after independently reproducing all nine original native prompts/tokens/text/finish in V45. Preserve original compiled BF16/engine42/.8/APCoff/DP6/TP1/PP1, exact original per-request seed42/caps/routes and2525-file closed API cache. Only read-only state extension; original14 controller cases plus source/cleanup tests pass, actual full contract/normalizer/explicitUUID Docker dryrun and image ID pass CPU. Native source-manifest adapter binds actual frozen V45 state methods. Require all six API responses including known85 loss to reproduce before reading GPU1 state; changed/partial controls retain failures and export no state. No actor/fullquality/Mirage/timing promotion. Pending Mirage numerical policy unchanged. Six physical0-5 exclusive/exclude6, queue22CPU195GiB700s, server16CPU64GiB; parent620s plus exact-owned-label container cleanup. At most6responses, no automatic GPU successor.')
    jobpath=PREP/'job.json';write(jobpath,job)
    if admit:
        queue=PERF/'gpu_queue.py';status=json.loads(subprocess.check_output(['/usr/bin/python3',str(queue),'status'],text=True))
        if status['paused'] or status['sensing_error'] is not None:raise ValueError('Queue unavailable')
        write(PREP/'primary_queue_check.json',status)
        result=subprocess.run(['/usr/bin/python3',str(queue),'enqueue',str(jobpath)],capture_output=True,text=True,check=True)
        write(PREP/'admission.json',dict(submitted=True,label=LABEL,spec_sha256=sha(path),stdout=result.stdout,max_responses=6,numerical_policy_changed=False))
    print(json.dumps(dict(prepared=True,admitted=admit,label=LABEL,spec_sha256=sha(path),native_nine_exact=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');main(parser.parse_args().admit)
