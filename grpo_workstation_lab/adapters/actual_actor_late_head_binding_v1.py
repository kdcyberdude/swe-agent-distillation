"""Reuse the exact direct-HTTP/V5 binding prefix for the one cold late actor row."""
import ast
import inspect
import json
from pathlib import Path
import tempfile

import actual_actor_head_rows_binding_v1 as prior
from actual_actor_head_rows_binding_v1 import ROOT,LAB,require,sha,linked

_tree=ast.parse(inspect.getsource(prior.freeze));_function=_tree.body[0]
_index=next(i for i,node in enumerate(_function.body) if isinstance(node,ast.Import) and any(n.name=='torch' for n in node.names))
_function.body=_function.body[:_index]
_source=ast.unparse(_tree).replace('grpo-lab-postupdatebase16diagv1.service','grpo-lab-postupdatebase17diagv1.service') \
    .replace('POSTUPDATEBASE16DIAGV1','POSTUPDATEBASE17DIAGV1') \
    .replace('actual_actor_fresh93_decode183_request_v1.json','actual_actor_fresh93_segment13_decode8_request_v1.json') \
    .replace('len(prompt) == 1302','len(prompt) == 12109').replace('len(steps) == 183','len(steps) == 8') \
    .replace("bound['sampled_token_count'] == 183","bound['sampled_token_count'] == 8")
_source+='''
    import torch
    require(len(config['targets'])==1,'One exact cold late row required')
    target=config['targets'][0];path=config_path.parent/(target['label']+'_head.json');row=read(path)
    hidden_path=Path(row['hidden_row_path']);links.append(linked(hidden_path))
    hidden=torch.load(hidden_path,map_location='cpu',weights_only=True)
    prefix=prompt+bound['generated_token_ids'][:7]
    require(row['observer_config_sha256']==sha(config_path) and row['native_request_id']==native
        and row['invocation_id']==before['invocation_id'] and row['worker_pid']==last['pid']
        and row['worker_start_ticks']==last['start_ticks'] and row['uuid']==last['gpu_uuid'] and row['pp_rank']==2
        and row['prefix_ids_sha256']==target['prefix_ids_sha256']==observer.ids_sha(prefix)
        and row['query_position']==target['query_position']==12115 and row['target_token_id']==target['target_token_id']==519
        and row['sampled_token_id']==steps[7]['sampled_token_id']==519
        and row['sampled_raw_logprob']==steps[7]['raw_model_logprob']
        and row['hidden_row_sha256']==sha(hidden_path),'Actual cold late row/native/worker/prefix association differs')
    require(hidden['kind']=='actual_actor_final_hidden_row_v1' and hidden['native_request_id']==native
        and hidden['query_position']==12115 and hidden['target_token_id']==519
        and hidden['hidden_row'].shape==(1,5376) and hidden['hidden_row'].dtype==torch.bfloat16,'Actual BF16 hidden header differs')
    arm=row['arming'];owner=read(arm['parent_owned']['path'])
    require(arm['root_authorized_once'] is True and arm['observer_config_sha256']==sha(config_path)
        and arm['parent_owned']['sha256']==sha(arm['parent_owned']['path']) and arm['invocation_id']==before['invocation_id']
        and all(owner.get(k)==before.get(k) for k in ('unit','control_group','invocation_id','main_pid','main_start_ticks')),
        'Root original late observer arming differs')
    links.extend((linked(config_path),linked(CANDIDATE_FILE)))
    for spec in links:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    for relative,value in source.items():require(sha(ROOT/relative)==value,'Cold late source changed: '+relative)
    value={'schema_version':1,'kind':'actual_cold_late_actor_head_evidence_v1','status':'actual_native_HTTP_all_PP_cold_late_row_bound',
        'original_service':before,'HTTP':linked(http_path),'binding':bound,'all_pp':all_pp,'config':linked(config_path),
        'selected_before':linked(before_path),'selected_after':linked(after_path),'record':linked(path),'hidden':linked(hidden_path),
        'source_sha256':source,'full_resident_weight_equivalence_verified':False,'optimizer_admission':False,
        'scope':'Actual cold-first-external base17 actor row, exact8 V5 native/worker/HTTP/allPP joins. Historical actor density is separate; no historical hidden equality assumed.'}
    with Path(output).open('x') as stream:json.dump(value,stream,sort_keys=True,allow_nan=False);stream.write('\\n')
    return value
'''
_namespace={**prior.__dict__,'CANDIDATE_FILE':__file__}
exec(compile(_source,__file__,'exec'),_namespace)
freeze=_namespace['freeze']


def validate(spec,pins):
    path=prior.cases.pinned(spec['path'],pins);require(sha(path)==spec['sha256'],'Cold late evidence changed')
    value=json.loads(path.read_text())
    require(value['kind']=='actual_cold_late_actor_head_evidence_v1' and value['optimizer_admission'] is False,'Exact cold late scope differs')
    for relative,digest in value['source_sha256'].items():
        require(pins.get(relative)==digest,'Cold late source missing from parent');prior.cases.pinned(ROOT/relative,pins)
    with tempfile.TemporaryDirectory() as directory:
        rebound=freeze(config_path=value['config']['path'],http_path=value['HTTP']['path'],
            before_path=value['selected_before']['path'],after_path=value['selected_after']['path'],output=Path(directory)/'rebound.json')
    require(rebound==value,'Original cold late evidence join changed')
    return value


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for name in ('config_path','http_path','before_path','after_path','output'):parser.add_argument('--'+name.replace('_','-'),required=True)
    freeze(**vars(parser.parse_args()))
