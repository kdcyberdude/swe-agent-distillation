"""Bind observational rows to the ordinary V5 committed native/HTTP request."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import live_sampler_binding_v2 as density
import real5_complete_capture_v2 as joining
import real5_matched_cast_first_call_v1 as historical
import genuine_episode_world3_replay_v1 as cases
import vllm30_actual_head_row_observer_v1 as observer
from qatservicev92_witness import stable

ROOT,LAB=observer.ROOT,observer.LAB
require=joining.require


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linked(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}


def selected(envelope):
    value=envelope['selected'];live=envelope['observed_live']
    require(live.get('observed_live') is True and all(live.get(key)==value.get('control_group' if key=='cgroup' else key)
        for key in ('main_pid','main_start_ticks','invocation_id','cgroup')),'Actual selected/live service witnesses disagree')
    return value


def freeze(*,config_path,http_path,before_path,after_path,output):
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text())
    require(config['kind']=='actual_actor_hidden_head_row_observer_config_v1'
        and config['unit']=='grpo-lab-postupdatebase16diagv1.service'
        and config['optimizer_admission'] is False,'Only the separately opted-in base matched-cast actor is admitted')
    source=dict(config['source_sha256']);links=[]
    def read(path):
        row=json.loads(Path(path).read_text());links.append(linked(path));return row
    http=read(http_path);before=selected(read(before_path));after=selected(read(after_path))
    require(stable(before)==stable(after) and before['unit']==config['unit'],'Original observer service continuity differs')
    parsed=urlsplit(http['url'])
    require(http.get('method')=='POST' and http.get('status')==200
        and parsed.scheme=='http' and parsed.hostname=='127.0.0.1' and parsed.port==8023
        and parsed.path=='/v1/chat/completions' and not parsed.query and not parsed.fragment
        and bool(before.get('listener_owner_pids')),'Actual direct loopback listener/HTTP receipt required')
    request=read(http['request_path']);response=read(http['raw_response_path'])
    require(sha(http['request_path'])==http['request_sha256']
        and sha(http['raw_response_path'])==http['raw_response_sha256'] and response==http['response']
        and all(http['original_owner'].get(k)==before.get(k)
            for k in ('main_pid','main_start_ticks','invocation_id','control_group','unit')),'Raw actual HTTP bytes or original service owner changed')
    frozen=json.loads((LAB/'reports/actual_actor_fresh93_decode183_request_v1.json').read_text())
    require(request==frozen,'Only unchanged original first request with generation cap183 is admitted')
    artifact=LAB/'experiments/POSTUPDATEBASE16DIAGV1';capture=artifact/'capture';resident=artifact/'resident'
    terminals=[(path,json.loads(path.read_text())) for path in capture.glob('terminal-*.json')]
    terminals=[(path,row) for path,row in terminals if row.get('request_id')==response.get('id')]
    require(len(terminals)==1,'Actual native terminal missing/duplicated')
    terminal_path,terminal=terminals[0];read(terminal_path);native=terminal['native_request_id']
    require(terminal['pid'] in {p['pid'] for p in before['unit_processes']},'Native terminal is outside original service')
    last=before['workers'][-1];suffix=hashlib.sha256(native.encode()).hexdigest()
    paths=list(capture.glob(f"worker-{last['pid']}-{suffix[:24]}-*.json"))
    records=sorted([(path,json.loads(path.read_text())) for path in paths],key=lambda pair:pair[1]['position'])
    steps=[read(path) for path,_ in records]
    prompt=response.get('prompt_token_ids');require(isinstance(prompt,list) and len(prompt)==1302,'Actual1302 HTTP prompt IDs required')
    prompt_sha=observer.ids_sha(prompt)
    require(len(steps)==183 and all(s['pid']==last['pid'] and s['position']==i
        and s['prompt_sha256']==prompt_sha and s['prompt_token_count']==len(prompt) for i,s in enumerate(steps)),
        'Exact183 durable committed last-PP worker receipts required')
    bound=density.bind_captured_completion(steps=steps,terminal=terminal,request_body=request,response=response,http_status=200)
    require(bound['sampled_token_count']==183 and terminal.get('stop_reason')==response['choices'][0].get('stop_reason'),
        'Actual HTTP/native/worker prompt or token count differs')
    all_pp=[]
    for worker in before['workers']:
        rank,pid=worker['pp_rank'],worker['pid']
        pre_path=resident/f'request-pp{rank}-{pid}-{suffix}.json';post_path=resident/f'post-request-pp{rank}-{pid}-{suffix}.json'
        pre,post=read(pre_path),read(post_path)
        common={'pid':pid,'pp_rank':rank,'boot_id':worker['boot_id'],'invocation_id':before['invocation_id'],
                'native_request_id':native,'policy_version':'base','loaded_lora_adapter_ids':[],
                'resident_receipt_sha256':worker['resident_sha256']}
        require(all(pre.get(k)==v and post.get(k)==v for k,v in common.items())
            and pre.get('event')=='zero_adapter_request_registered' and pre.get('lora_request') is None
            and pre.get('prompt_sha256')==prompt_sha and pre.get('prompt_token_count')==len(prompt)
            and post.get('event')=='selected_base_unchanged_after_native_finish'
            and post.get('request_receipt_sha256')==sha(pre_path) and post.get('selected_base_identity_unchanged') is True
            and post.get('selected_tensors')==worker['selected_tensors'] and post.get('quant_samples')==worker['quant_samples']
            and type(pre.get('time_ns')) is int and type(post.get('time_ns')) is int and post['time_ns']>=pre['time_ns'],
            'Actual all-PP zero-adapter selected-base/native finish differs')
        all_pp.append({'pp_rank':rank,'before':linked(pre_path),'after':linked(post_path)})
    # Import witnesses bind the terminal and selected PP2 actor row to the unchanged V5 source.
    for pid,module in ((terminal['pid'],'vllm.v1.engine.output_processor'),(last['pid'],'vllm.v1.worker.gpu.model_runner')):
        activation_paths=list((artifact/'imports').glob(f'activate-{pid}-*.json'));require(len(activation_paths)==1,'Actual activation witness missing')
        activation=read(activation_paths[0]);boot=activation['boot_id']
        module_paths=list((artifact/'imports').glob(f'import-{pid}-{boot}-{module.replace(".","_")}.json'))
        require(len(module_paths)==1,'Actual module import missing');imported=read(module_paths[0])
        relative,old,new=joining.resident.PINNED[module]
        require(imported.get('event')=='module_imported' and imported.get('module')==module
            and imported.get('staged_sha256')==new and imported.get('installed_sha256')==old
            and imported.get('module_file')==str(joining.resident.STAGED/relative)
            and imported.get('invocation_id')==before['invocation_id'],'Actual staged source import differs')
    import torch
    learner_path=LAB/'experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_worst_head_rows.pt'
    learner=torch.load(learner_path,map_location='cpu',weights_only=True)
    learner_result_path=LAB/'experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_result.json';learner_result=read(learner_result_path)
    hist_evidence,hist_case=historical.validate_evidence(learner_result['first_call_evidence'],config['source_sha256'])
    require(prompt==hist_case['prompt'],'Actual/historical first prompt changed')
    captures=[]
    for target in config['targets']:
        require(target['reference']['first_call_evidence']==learner_result['first_call_evidence'], 'Actor target historical binding differs')
        path=config_path.parent/f"{target['label']}_head.json";row=read(path)
        hidden_path=Path(row['hidden_row_path']);links.append(linked(hidden_path))
        hidden=torch.load(hidden_path,map_location='cpu',weights_only=True)
        index=target['reference']['action_index'];worker=steps[index]
        prefix=prompt+bound['generated_token_ids'][:index]
        require(row['observer_config_sha256']==sha(config_path) and row['native_request_id']==native
            and row['invocation_id']==before['invocation_id'] and row['worker_pid']==last['pid']
            and row['worker_start_ticks']==last['start_ticks'] and row['uuid']==last['gpu_uuid'] and row['pp_rank']==2
            and row['prefix_ids_sha256']==target['prefix_ids_sha256']==observer.ids_sha(prefix)
            and row['query_position']==target['query_position']==len(prefix)-1
            and row['target_token_id']==target['target_token_id']==hist_case['generated'][index]
            and row['sampled_token_id']==worker['sampled_token_id']==bound['generated_token_ids'][index]
            and row['sampled_raw_logprob']==worker['raw_model_logprob']
            and row['hidden_row_sha256']==sha(hidden_path),'Actual selected actor row/native/worker/prefix scope differs')
        require(hidden['kind']=='actual_actor_final_hidden_row_v1' and hidden['native_request_id']==native
            and hidden['query_position']==row['query_position'] and hidden['target_token_id']==row['target_token_id']
            and hidden['hidden_row'].shape==(1,5376) and hidden['hidden_row'].dtype==torch.bfloat16,
            'Actual saved BF16 actor hidden tensor/header differs')
        arm=row['arming'];owner=read(arm['parent_owned']['path'])
        require(arm['root_authorized_once'] is True and arm['observer_config_sha256']==sha(config_path)
            and arm['parent_owned']['sha256']==sha(arm['parent_owned']['path']) and arm['invocation_id']==before['invocation_id']
            and all(owner.get(k)==before.get(k) for k in ('unit','control_group','invocation_id','main_pid','main_start_ticks')),
            'Root original arming/service owner changed')
        position=learner['action_indices'].index(index)
        require(int(learner['target_ids'][position])==row['target_token_id'],'Learner saved target row differs')
        captures.append({'record':linked(path),'hidden':linked(hidden_path),'action_index':index,'learner_row_index':position,
            'historical_actor_score':hist_case['server_scores'][index],'historical_learner_score':learner_result['learner_scores'][index],
            'actual_actor_prefix_reproduced':prefix==hist_case['prompt']+hist_case['generated'][:index],
            'actual_vs_historical_target_density':abs(row['target_raw_logprob']-hist_case['server_scores'][index])})
    links.extend((linked(config_path),linked(learner_path),linked(__file__),linked(observer.__file__)))
    for spec in links:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    for relative,value in source.items():require(sha(ROOT/relative)==value,'Actual row source changed: '+relative)
    value={'schema_version':1,'kind':'actual_actor_and_learner_common_head_evidence_v1','status':'actual_native_HTTP_all_PP_actor_rows_bound',
        'original_service':before,'HTTP':linked(http_path),'binding':bound,'all_pp':all_pp,'config':linked(config_path),
        'selected_before':linked(before_path),'selected_after':linked(after_path),
        'captures':captures,'learner_rows':linked(learner_path),'learner_reference':linked(learner_result_path),
        'source_sha256':source,'full_resident_weight_equivalence_verified':False,'optimizer_admission':False,
        'scope':'Actual V5 committed neutral native/worker/HTTP/all-PP request joined to actual observed actor rows. Historical prefix/density agreement is reported separately; full resident weights are not proved.'}
    output=Path(output)
    with output.open('x') as stream:json.dump(value,stream,sort_keys=True,allow_nan=False);stream.write('\n')
    return value


def validate(spec,pins):
    path=cases.pinned(spec['path'],pins);require(sha(path)==spec['sha256'],'Actor-row evidence changed')
    value=json.loads(path.read_text())
    require(value['kind']=='actual_actor_and_learner_common_head_evidence_v1' and value['optimizer_admission'] is False,
        'Actual actor/learner diagnostic scope differs')
    for relative,digest in value['source_sha256'].items():
        require(pins.get(relative)==digest,'Actual actor source missing from parentmanifest');cases.pinned(ROOT/relative,pins)
    # Rebind the original exact raw records again; the existing evidence is never overwritten.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        rebound=freeze(config_path=value['config']['path'],http_path=value['HTTP']['path'],
            before_path=value['selected_before']['path'],after_path=value['selected_after']['path'],output=Path(directory)/'rebound.json')
    require(rebound==value,'Actor-row actual raw joining changed')
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('config_path','http_path','before_path','after_path','output'):parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args();freeze(**vars(args))
