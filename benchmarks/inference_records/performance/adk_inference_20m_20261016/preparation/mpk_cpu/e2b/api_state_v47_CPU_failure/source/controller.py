"""Observe the reproducing compiled E2B API control without changing execution."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import threading
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
import inference_adk_e2b_eager_canary_v2 as identity
from inference_adk_e2b_batch_control import choices
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha


def compiled_workers(reports,owners,uuids):
    if len(reports)!=6 or {r['uuid'] for r in reports}!=set(uuids):raise ValueError('Require six original native workers')
    rows=[];groups=set()
    for report in reports:
        ranks={int(match[1]) for item in report['lineage'] if (match:=re.fullmatch(r'VLLM::EngineCore_DP([0-5])',item['title']))}
        if (len(ranks)!=1 or report['lineage'][0]['pid']!=report['pid'] or
                any(a['parent_pid']!=b['pid'] for a,b in zip(report['lineage'],report['lineage'][1:]))):
            raise ValueError('Require actual worker ancestry to one global DP engine')
        rank=ranks.pop()
        if ((report['data_parallel'],report['data_parallel_rank']) not in ((1,0),(6,rank)) or
                (report['tensor_parallel'],report['pipeline_parallel'])!=(1,1) or
                (report['worker_class'],report['worker_module'])!=('Worker','vllm.v1.worker.gpu_worker') or
                (report['dtype'],report['quantization'],report['context_length'],report['seed'],report['enforce_eager'])!=('torch.bfloat16',None,32768,42,False) or
                report['cache_dtype']!='auto' or report['prefix_caching'] or report['fast_prefill']):
            raise ValueError('Preserve the original compiled native BF16 E2B policy')
        matches=[r for r in owners if r['uuid']==report['uuid'] and r['namespace_pids'][-1]==report['pid']]
        if len(matches)!=1:raise ValueError('Require actual RPC PID/UUID corroboration by NVML')
        owner=matches[0];groups.add(owner['cgroup_sha256']);rows.append(dict(rank=rank,uuid=report['uuid'],pid=owner['pid'],container_pid=report['pid'],name=owner['name']))
    if {r['rank'] for r in rows}!=set(range(6)) or len(groups)!=1 or not owners or any(r['cgroup_sha256'] not in groups for r in owners):
        raise ValueError('Require six unique DP ranks and no unrelated owners')
    return sorted(rows,key=lambda r:r['rank'])


def contract(spec):
    baseline=Path(spec['baseline_spec']);failure=Path(spec['API_failure']);control=Path(spec['native_state_control'])
    for path,key in [(baseline,'baseline_spec_sha256'),(failure,'API_failure_sha256'),(control,'native_state_control_sha256'),(Path(spec['public_input']),'public_input_sha256')]:
        if sha(path)!=spec[key]:raise ValueError('Retained original control changed')
    original=json.loads(baseline.read_text());failed=json.loads(failure.read_text());observed=json.loads(control.read_text())
    if (not failed['completed'] or failed['examples']!=6 or failed['native_correct_candidate_incorrect']!=[dict(dataset='gsm8k',index=85)] or
            not observed['completed'] or not observed['exact_original_nine_response_control_reproduced'] or observed['model_responses']!=9):
        raise ValueError('Require closed original API failure and reproducing native state control')
    for name,digest in observed['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Closed native state evidence changed')
    config=copy.deepcopy(spec['overrides']);expected=copy.deepcopy(original['overrides']);config.pop('port');expected.pop('port')
    if config['vllm_extra_args'][-2:]!=['--worker-extension-cls','inference_e2b_native_state.E2BNativeStateProbe']:
        raise ValueError('Only add the read-only native state extension')
    config['vllm_extra_args']=config['vllm_extra_args'][:-2]
    if (config!=expected or spec['image_id']!=original['image_id'] or spec['serving_gpu_uuids']!=original['serving_gpu_uuids'] or
            spec['prepared_sources_sha256']!=original['prepared_sources_sha256']):raise ValueError('Preserve complete original compiled API policy')
    for name,digest in spec['state_sources_sha256'].items():
        if sha(Path(spec['state_bundle'])/name)!=digest:raise ValueError('Read-only state source changed')
    native_spec=Path(spec['native_control_spec'])
    if observed['source_sha256'].get(str(native_spec))!=sha(native_spec):raise ValueError('Require the actual native state source contract')
    native_sources={Path(name).name:digest for name,digest in json.loads(native_spec.read_text())['source_sha256'].items()}
    if any(native_sources.get(name)!=digest for name,digest in spec['state_sources_sha256'].items()):
        raise ValueError('Use the same read-only state methods as the reproducing native control')
    public=json.loads(Path(spec['public_input']).read_text());request_path=next(Path(p) for p in failed['source_sha256'] if p.endswith('/functional/requests.jsonl'));response_path=next(Path(p) for p in failed['source_sha256'] if p.endswith('/functional/outputs.jsonl'))
    for path in [request_path,response_path]:
        if sha(path)!=failed['source_sha256'][str(path)]:raise ValueError('Original six-response API work changed')
    requests=list(map(json.loads,request_path.read_text().splitlines()));responses=list(map(json.loads,response_path.read_text().splitlines()))
    if len(requests)!=len(responses) or len(requests)!=6 or public!=requests or {r['index'] for r in requests}!={0,17,34,51,68,85}:
        raise ValueError('Preserve exact first original six API requests')
    seed=Path(spec['cache_seed']);manifest=seed/'manifest.json'
    if sha(manifest)!=spec['cache_manifest_sha256']:raise ValueError('Closed API cache manifest changed')
    cache=json.loads(manifest.read_text())
    if cache['image_id']!=spec['image_id'] or cache['API_failure_sha256']!=spec['API_failure_sha256'] or not cache['files']:
        raise ValueError('Reuse only the exact closed API compiler cache')
    for row in cache['files']:
        path=Path(row['relative'])
        if path.is_absolute() or '..' in path.parts or not (path.parts[0]=='cache' or path.parts[:2]==('tmp','torchinductor_root')):
            raise ValueError('Cache path must remain within the private run')
        source=seed/path
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Closed API compiler bytes changed')
    return public,responses,cache


def screen(selected,config,directory,worker,*,clock,spec,context):
    requests,expected,_=context;folder=directory/'api_state_control';folder.mkdir();lock=threading.Lock();began=clock()
    previous=identity.validated_workers;identity.validated_workers=compiled_workers
    try:workers=identity.identify(config,directory,spec['serving_gpu_uuids'])
    finally:identity.validated_workers=previous
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        parsed=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=parsed),indent=2)+'\n')
        keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')]
        if not keys or any(parsed[k]!=0 for k in keys):raise ValueError('Require raw zero preemption counters')
    metrics('before');calls=[]
    for request in requests:
        call=copy.deepcopy(request);physical=request['index']%6;actual=next(r for r in workers if r['uuid']==native.UUIDS[physical])
        if actual['rank']!=request['rank']:raise ValueError('Original request routing does not match actual native worker')
        if call['payload']['model']!=config['model']:raise ValueError('Preserve original model payload')
        calls.append(call)
    with (folder/'requests.jsonl').open('w') as stream:
        for call in calls:stream.write(json.dumps(call)+'\n')
    with (folder/'responses.jsonl').open('w') as stream:
        def execute(call):
            before=time.monotonic_ns();reply=post(config['port'],'v1/completions',call['payload'],call['rank'])
            row=dict(dataset=call['dataset'],index=call['index'],rank=call['rank'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
            with lock:stream.write(json.dumps(row)+'\n');stream.flush()
            choices(reply,[call['payload']['prompt']]);return row
        with ThreadPoolExecutor(max_workers=6) as pool:responses=list(pool.map(execute,calls))
    metrics('after');reproduced=all(all(a['reply']['choices'][0][key]==b['reply']['choices'][0][key] for key in ['token_ids','text','finish_reason']) for a,b in zip(responses,expected,strict=True));snapshot=False
    if reproduced:
        target=next(r for r in responses if r['index']==85);prompt=next(r['payload']['prompt'] for r in calls if r['index']==85)
        reply=post(config['port'],'collective_rpc',dict(method='e2b_native_state',args=[native.UUIDS[1],prompt,target['reply']['choices'][0]['token_ids']],timeout=120))
        (folder/'state_rpc.json').write_text(json.dumps(reply,indent=2)+'\n');snapshot=(directory/'e2b_state/state.json').is_file()
        if not snapshot:raise ValueError('Missing actual GPU1 read-only state report')
    result=dict(completed=True,promoted=False,API_control_reproduced=reproduced,read_only_state_captured=snapshot,model_responses=6,full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,measured_seconds=clock()-began,
        scope='Exactoriginal six firstAPI requests on verified original compiledBF16/engine42/.8/DP6/APCoff physicalGPUs; read-only native extension only. Require exact prior API token/text/finish reproduction before taking GPU1 loadedstate snapshot. Known case85 loss remains binding. No precision/cap/seed/policy waiver, fullquality, speed or Mirage promotion. CPU logical token buffers and registeredtensor hashes do not prove full GPUinput history or causal rootcause.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    context=contract(spec)
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec,context=context);previous=benchmark.docker_command
        def docker(*a,**kw):
            for row in context[2]['files']:
                target=a[2]/row['relative'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(spec['cache_seed'])/row['relative'],target)
            command=previous(*a,**kw);i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);i=command.index('--entrypoint')
            command[i:i]=['--label','gemma_swe_inference_job='+spec['label'],'--mount',f'type=bind,source={spec["state_bundle"]},target=/native_state,readonly','-e','PYTHONPATH=/native_state','-e','VLLM_SERVER_DEV_MODE=1','-e','ADK_NATIVE_IDENTITY_DIR=/kaggle/working/e2b_identity','-e','ADK_NATIVE_STATE_DIR=/kaggle/working/e2b_state'];return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup);directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory']);result=json.loads((directory/'summary.json').read_text())
    if not result['API_control_reproduced'] or not result['read_only_state_captured']:raise ValueError('API observation control failed to reproduce')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
