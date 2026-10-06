"""Exactly two sequential engineering pilot episodes in one root-owned CPU lease."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters')]
from real5_matched_cast_group_entry_v1 import owner_gate
from group_rollout_real5_v1 import run_bounded
from real5_cleanup_v1 import AttemptDockerCleanup
import launch_postupdate26_parallel_parent_v1 as parent


def jsonl(path):return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]
def sha_bytes(raw):return hashlib.sha256(raw).hexdigest()


def validate_episode(row,run_dir,probe_manifest,probe):
    result=parent.load(run_dir/'result.json');args=row['argv']
    policy='base' if row['arm']=='base' else 'engineering26-p1'
    expected_alias=probe.controls.MODEL if row['arm']=='base' else probe.controls.ALIAS
    expected={'status':'complete','instance_id':row['instance_id'],'model':probe.controls.MODEL,'policy_base':probe.controls.MODEL,'policy_version':policy,'served_model_alias':expected_alias,'summary_model_alias':probe.controls.MODEL,'context_window':32768,'max_output_tokens_per_call':2048,'max_steps':24,'tool_timeout_seconds':60,'capture_training_data':True,'harness':'mini-swe-agent','history_mode':'summary','server_config_sha256':probe_manifest['server_config_sha256'],'sampling':{'temperature':1.0,'top_p':1.0,'seed':row['seed']}}
    parent.require(all(result.get(key)==value for key,value in expected.items()),'Actual complete episode policy/config/seed differs')
    if row['arm']=='candidate':parent.require(result.get('policy_checkpoint')==probe_manifest['adapter_tensor_sha256'],'Actual episode adapter SHA differs')
    parent.require(type((result.get('verification') or {}).get('resolved')) is bool and bool(result.get('grader_version')) and bool(result.get('grader_image_id')),'Actual grader result/provenance missing')
    parent.require(parent.p.sha(run_dir/'server_config.json')==probe_manifest['server_config_sha256'],'Captured server config changed')
    calls=jsonl(run_dir/'actual_http_calls.jsonl');parent.require(bool(calls),'Actual raw HTTP capture missing')
    joined=[]
    for call in calls:
        parent.require(call.get('origin')=='actual_loopback_HTTP' and call.get('http_status')==200 and call.get('method')=='POST' and call.get('request_kind') in ('agent','frozen_compactor'),'Actual clean classified HTTP required')
        raw_request,raw_response=call['request_body_utf8'].encode(),call['response_body_utf8'].encode()
        parent.require(sha_bytes(raw_request)==call['request_body_sha256'] and sha_bytes(raw_response)==call['response_body_sha256'],'Raw HTTP request/response digest differs')
        body,response=json.loads(raw_request),json.loads(raw_response)
        expected_model=expected_alias if call['request_kind']=='agent' else probe.controls.MODEL
        parent.require(body.get('model')==expected_model and body.get('seed')==row['seed'] and body.get('include_reasoning') is True,'Actual agent/base-compactor alias/seed/capture differs')
        parent.require(call['proxy_upstream_endpoint']==probe_manifest['base_url'] and call['url'].endswith('/v1/chat/completions'),'Actual raw HTTP upstream differs')
        cap=body.get('max_tokens');parent.require(type(cap) is int and 0<cap<=2048,'Actual output cap differs')
        native=probe.join(probe_manifest,body,response)
        joined.append({'request_kind':call['request_kind'],'request_id':response['id'],'raw_request_sha256':call['request_body_sha256'],'raw_response_sha256':call['response_body_sha256'],'native_all_PP':native})
    learning=jsonl(run_dir/'training_calls.jsonl');agent=[row for row in calls if row['request_kind']=='agent']
    parent.require(len(learning)==len(agent)==result['model_calls'] and bool(learning),'Actual learning call count differs')
    for call in learning:
        scores=call.get('selected_logprobs',[]);ids=call.get('completion_token_ids',[]);prompt=call.get('prompt_token_ids',[])
        parent.require(len(scores)==len(ids)>0 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in scores) and len(prompt)+len(ids)<=32768 and len(ids)<=2048,'Actual finite sampled scores/combined32k capture differs')
        parent.require(call.get('policy_version')==policy and call.get('served_model')==expected_alias,'Actual captured learner policy differs')
    return {'status':'complete','arm':row['arm'],'task_number':row['task_number'],'instance_id':row['instance_id'],'seed':row['seed'],'resolved':result['verification']['resolved'],'grader_version':result['grader_version'],'grader_image_id':result['grader_image_id'],'rollout_id':result['rollout_id'],'result_sha256':parent.p.sha(run_dir/'result.json'),'actual_HTTP_requests':len(calls),'actual_HTTP_raw_and_all3PP_joins':joined,'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,'learning_gain_or_density_equivalence_qualified':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);args=parser.parse_args();path=args.manifest.resolve();manifest=parent.load(path)
    parent.require(manifest['id'] in ('POSTUPDATEPAIR26_5090V1','POSTUPDATEPAIR26_4090V1') and manifest['canonical_matched_policy_qualified'] is False,'Exact engineering pair required')
    FunctionType(owner_gate.__code__,{**owner_gate.__globals__,'UNIT':manifest['unit']})(path.parent)
    parent.parent.verify_pins(manifest['source_sha256'])
    bounds=parent.load(path.parent/'parent_pair_effective_bounds_v1.json');parent.require(bounds['process_MemoryMax_bytes']==4294967296 and bounds['Docker_memory_limit_bytes']==8589934592,'Actual bounded process/Docker scope missing')
    candidate=parent.load(manifest['actor_CPU_candidate']['path']);parent.require(parent.p.sha(Path(manifest['actor_CPU_candidate']['path']))==manifest['actor_CPU_candidate']['sha256'],'Pair actor source candidate changed')
    probe=importlib.import_module(Path(candidate['sync_probe']['entry']).stem)
    probe_manifest=parent.load(Path(candidate['sync_probe']['manifest']))
    sync=parent.load(Path(manifest['sync_result_path']));parent.require(sync['adapter_loaded_and_selected_on_all3PP_verified'] is True,'Actual adapter sync must pass before paired episodes')
    commands=manifest['pair_commands'];parent.require(len(commands)==2 and {row['arm'] for row in commands}=={'base','candidate'} and len({row['seed'] for row in commands})==1,'Exact one same-seed pair required')
    results=[]
    for row in commands:
        parent.selected_snapshot(candidate)
        run_dir=Path(row['argv'][row['argv'].index('--output-dir')+1]);parent.require(run_dir.parent.parent==path.parent and not run_dir.exists(),'Create-only exact pair attempt required')
        parent.create_private(run_dir.parent);parent.create_private(run_dir)
        try:
            code=run_bounded(row['argv'],run_dir,manifest['episode_timeout_seconds'],{**os.environ,**row['required_environment'],'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':''})
            parent.require(code==0,'Episode failed; inspect owned controller.log')
            probe.service_gate(probe_manifest)
            result=validate_episode(row,run_dir,probe_manifest,probe)
        finally:
            cleanup=AttemptDockerCleanup()(run_dir)
            parent.p.create(run_dir/'parent_owned_Docker_cleanup_v1.json',cleanup)
        result['Docker_cleanup_verified']=cleanup['reconciled'];results.append(result)
        parent.p.create(path.parent/('arm_'+row['arm']+'_result.json'),result)
    parent.require(results[0]['grader_version']==results[1]['grader_version'] and results[0]['grader_image_id']==results[1]['grader_image_id'],'Pair grader changed')
    parent.p.create(path.parent/'result.json',{'status':'two_sequential_same_hardware_engineering_episodes_complete','results':results,'canonical_matched_policy_qualified':False,'learning_gain_or_density_equivalence_qualified':False,'retry_count':0})
    print(json.dumps({'status':'complete','task_number':commands[0]['task_number'],'episodes':2,'canonical_matched_policy_qualified':False}),flush=True)


if __name__=='__main__':main()
