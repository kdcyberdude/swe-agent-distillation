"""Repeat the bounded E2B canary after proving native worker/rank/UUID identity."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import inference_adk_e2b_eager_canary as original
from inference_adk_request_screen import post,sha

CANARY=original.screen


def validated_workers(reports,owners,uuids):
    if len(reports)!=6 or {r['uuid'] for r in reports}!=set(uuids):
        raise ValueError('Require six native model workers on the original GPUs')
    rows=[];groups=set()
    for report in reports:
        ranks={int(match[1]) for item in report['lineage']
            if (match:=re.fullmatch(r'VLLM::EngineCore_DP([0-5])',item['title']))}
        if len(ranks)!=1 or report['lineage'][0]['pid']!=report['pid']:
            raise ValueError('Require actual worker ancestry to one global DP engine')
        if any(a['parent_pid']!=b['pid'] for a,b in zip(report['lineage'],report['lineage'][1:])):
            raise ValueError('Broken worker process ancestry')
        rank=ranks.pop()
        if ((report['data_parallel'],report['data_parallel_rank']) not in ((1,0),(6,rank)) or
                (report['tensor_parallel'],report['pipeline_parallel'])!=(1,1) or
                (report['worker_class'],report['worker_module'])!=('Worker','vllm.v1.worker.gpu_worker') or
                (report['dtype'],report['quantization'],report['context_length'],report['seed'])!=('torch.bfloat16',None,32768,42) or
                not report['enforce_eager'] or report['cache_dtype']!='auto' or report['prefix_caching'] or report['fast_prefill']):
            raise ValueError('Native serving policy or worker changed')
        matches=[r for r in owners if r['uuid']==report['uuid'] and r['namespace_pids'][-1]==report['pid']]
        if len(matches)!=1:raise ValueError('RPC PID/UUID must match one actual NVML GPU owner')
        owner=matches[0];groups.add(owner['cgroup_sha256'])
        rows.append(dict(rank=rank,uuid=report['uuid'],pid=owner['pid'],container_pid=report['pid'],name=owner['name']))
    if {r['rank'] for r in rows}!=set(range(6)) or len(groups)!=1:
        raise ValueError('Require unique six DP ranks in one serving container')
    if not owners or any(r['cgroup_sha256'] not in groups for r in owners):
        raise ValueError('Unrelated GPU owner in the exclusive six-GPU allocation')
    return sorted(rows,key=lambda r:r['rank'])


def identify(config,directory,uuids):
    folder=directory/'e2b_identity';folder.mkdir(exist_ok=True)
    reply=post(config['port'],'collective_rpc',dict(method='e2b_native_identity',timeout=60))
    (folder/'collective_rpc.json').write_text(json.dumps(reply,indent=2)+'\n')
    deadline=time.monotonic()+15
    while len(list(folder.glob('GPU-*.json')))!=6 and time.monotonic()<deadline:time.sleep(.1)
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'],text=True,timeout=10)
    (folder/'nvml_raw.txt').write_text(raw);owners=[]
    for line in raw.splitlines():
        uuid,pid,name=[value.strip() for value in line.split(',',2)]
        if uuid not in uuids:continue
        path=Path('/proc')/pid
        status=dict(row.split(':',1) for row in (path/'status').read_text().splitlines() if ':' in row)
        owners.append(dict(uuid=uuid,pid=int(pid),name=name,namespace_pids=[int(v) for v in status['NSpid'].split()],
            cgroup_sha256=hashlib.sha256((path/'cgroup').read_bytes()).hexdigest()))
    (folder/'nvml_processes.json').write_text(json.dumps(owners,indent=2)+'\n')
    reports=[json.loads(path.read_text()) for path in sorted(folder.glob('GPU-*.json'))]
    rows=validated_workers(reports,owners,uuids)
    result=dict(configured_CUDA_UUID_mask=uuids,actual_workers=rows,
        physical_gpu_to_DP_rank={str(i):next(r['rank'] for r in rows if r['uuid']==uuid) for i,uuid in enumerate(original.original.native.UUIDS)},
        scope='Global DP rank from actual EngineCore ancestor; native worker CUDA UUID/PID corroborated by NVML and host NSpid. Extra CUDA owners require the same container cgroup. Header routing uses this observed map, preserving each case original physical GPU. No arithmetic override.')
    (folder/'verified_mapping.json').write_text(json.dumps(result,indent=2)+'\n')
    return rows


def screen(selected,config,directory,worker,*,clock,spec,context):
    rows=identify(config,directory,spec['serving_gpu_uuids']);effective=copy.deepcopy(spec)
    effective['serving_gpu_uuids']=[r['uuid'] for r in rows]
    previous=original.actual_workers
    original.actual_workers=lambda uuids:rows if uuids==effective['serving_gpu_uuids'] else []
    try:return CANARY(selected,config,directory,worker,clock=clock,spec=effective,context=context)
    finally:original.actual_workers=previous


def run(args,spec):
    bundle=Path(spec['identity_bundle']);module=bundle/'inference_e2b_native_identity.py'
    if sha(module)!=spec['identity_source_sha256']:raise ValueError('Native RPC identity source changed')
    flags=spec['overrides']['vllm_extra_args']
    if flags[flags.index('--worker-extension-cls')+1]!='inference_e2b_native_identity.E2BNativeIdentity':
        raise ValueError('Require only the read-only native identity extension')
    previous=original.original.native.run
    def native_run(args,settings,configure):
        def setup(benchmark):
            configure(benchmark);docker=benchmark.docker_command
            def command(*a,**kw):
                result=docker(*a,**kw);i=result.index('--entrypoint')
                result[i:i]=['--mount',f'type=bind,source={bundle},target=/native_identity,readonly',
                    '-e','PYTHONPATH=/native_identity','-e','ADK_NATIVE_IDENTITY_DIR=/kaggle/working/e2b_identity']
                return result
            benchmark.docker_command=command
        return previous(args,settings,configure=setup)
    original.screen=screen;original.original.native.run=native_run
    try:original.run(args,spec)
    finally:original.original.native.run=previous;original.screen=CANARY


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
