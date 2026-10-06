"""Additive CPU joins of terminal TRAIN captures; original outcomes remain durable."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import long32k_train_K6_group_entry_v1 as frozen
import live_sampler_binding_v2 as binding
import postupdate27_sync_probe_v2 as probe

require,load,p=frozen.require,frozen.load,frozen.p
MANIFEST=LAB/'experiments/LONG32KTRAINK6COLLECT1/manifest.json'
MANIFEST_SHA='5a08ea3f9c66f5c2bfadc21b24ce79c90746ab384cd36d087709f869cceb80a0'
BINDING_SHA='f52d15db97a309de47fb56ec32f8132447dee95df45fc68a1b15bfa0aba1c02c'
PARSER=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py'
PARSER_SHA='ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92'
SEEDS=tuple(range(2026100310,2026100316))
OPTIONAL_COMPACTION_FILES=('context_events.jsonl','frozen_compactor_raw_calls.jsonl',
    'summary_projection_receipts_v1.jsonl')
native_join=FunctionType(probe.join.__code__,{**probe.__dict__,
    'actor':frozen.actor,'bind_captured_completion':binding.bind_captured_completion})


class Probe:
    controls=frozen.actor.controls
    join=staticmethod(native_join)


def terminal_gate(index,row,run,original,raw,cleanup,bound,wall):
    require(type(index) is int and 0<=index<6,'Fixed attempt index required')
    expected={'attempt_index':index,'task_number':19,'instance_id':'rich_4070','seed':SEEDS[index]}
    require(all(row.get(k)==v and original.get(k)==v for k,v in expected.items())
        and row.get('arm')=='base' and original.get('output_directory')==str(run),
        'Original fixed TRAIN attempt identity differs')
    require(original.get('status') in ('complete','error'),'Only original terminal complete/error receipts permitted')
    if original['status']=='error':
        require(original.get('error_type')=='ValueError'
            and original.get('error')=='HTTP/native terminal reason mismatch'
            and original.get('raw_artifacts_preserved') is True,'Only the exact recorded parser mismatch is recoverable')
    require(original.get('not_started_due_group_budget') is False
        and original.get('effective_runner_timeout_seconds')==1800
        and original.get('Docker_cleanup_verified') is True and cleanup.get('reconciled') is True
        and cleanup.get('owned_after')==[],'Actual terminal attempt and Docker reconciliation required')
    require(bound.get('configured_runner_timeout_seconds')==1800
        and bound.get('effective_runner_timeout_seconds')==1800
        and bound.get('partial_attempt_due_to_group_budget_permitted') is False
        and wall.get('effective_runner_timeout_seconds')==1800
        and type(wall.get('actual_runner_wall_seconds')) in (int,float)
        and wall['actual_runner_wall_seconds']>0
        and wall['actual_runner_wall_seconds']==original.get('actual_runner_wall_seconds'),
        'Original full launched attempt bound/wall differs')
    require(raw.get('status')=='complete' and raw.get('instance_id')=='rich_4070'
        and raw.get('max_steps')==128 and raw.get('compaction_threshold')==24576
        and raw.get('summary_max_tokens')==2048 and raw.get('context_window')==32768
        and (raw.get('sampling') or {}).get('seed')==SEEDS[index],
        'Original complete raw runner and exact compaction bounds required')
    resolved=(raw.get('verification') or {}).get('resolved')
    require(type(resolved) is bool and original.get('failure_counted') is
        (original['status']=='error' or not resolved),'Original failed outcome must remain counted')
    require(all(raw.get(k) for k in ('snapshot_head','base_commit','grader_version','grader_image_id')),
        'Original reset/task/grader provenance missing')


def native_source_links(joined,m):
    terminals={}
    for path in (frozen.actor.ARTIFACT/'capture').glob('terminal-*.json'):
        row=load(path);terminals.setdefault(row.get('native_request_id'),[]).append(path)
    last=next(worker for worker in m['workers'] if worker['pp_rank']==2)
    links=[]
    for call in joined:
        value=call['native_all_PP'];native=value['native']['native_request_id']
        matches=terminals.get(native,[]);require(len(matches)==1,'Unique saved native terminal required')
        terminal=matches[0];require(p.sha(terminal)==value['native_terminal_sha256'],'Saved terminal changed after join')
        pattern='worker-%d-%s-*.json'%(last['pid'],hashlib.sha256(native.encode()).hexdigest()[:24])
        paths=sorted((frozen.actor.ARTIFACT/'capture').glob(pattern))
        require(len(paths)==len(value['native']['generated_token_ids']),'Complete saved worker capture links required')
        inventory=[{'path':str(path.relative_to(ROOT)),'sha256':p.sha(path)} for path in paths]
        links.append({'request_id':call['request_id'],'native_request_id':native,
            'terminal_path':str(terminal),'terminal_sha256':p.sha(terminal),
            'worker_capture_directory':str(frozen.actor.ARTIFACT/'capture'),'worker_capture_glob':pattern,
            'worker_capture_count':len(paths),'worker_capture_inventory_sha256':hashlib.sha256(
                json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'worker_inventory_encoding':'SHA256(json.dumps([{path relative to ROOT, sha256}], sorted by path, sort_keys=True, separators=(comma,colon)))'})
    return links


def absent_compaction_gate(raw,captured,missing):
    if not missing:return
    require(set(missing)<=set(OPTIONAL_COMPACTION_FILES)
        and raw.get('context_management',{}).get('summary_count')==0
        and captured['actual_compactions']==0 and captured['raw_frozen_compactor_calls']==0
        and captured['raw_to_acting_API_projection_proof']['projection_records']==0
        and all(call['request_kind']=='agent' for call in captured['actual_HTTP_raw_and_all3PP_joins']),
        'Absent optional artifacts require actual zero-summary/compactor/projection evidence')


def recover(index):
    require(type(index) is int and 0<=index<6,'Fixed attempt index required')
    require(p.sha(MANIFEST)==MANIFEST_SHA,'Original collection manifest changed')
    m=load(MANIFEST)
    require(m['id']==frozen.ID and m['unit']==frozen.UNIT
        and m['optimizer_admission'] is False and m['canonical_matched_policy_qualified'] is False,
        'Original collection-only TRAIN manifest required')
    require(len(m['episodes'])==6 and [(row['attempt_index'],row['seed']) for row in m['episodes']]
        ==list(enumerate(SEEDS)),'All six original fixed seeds must remain in denominator')
    frozen.old.parent.verify_pins(m['source_sha256'])
    require(p.sha(Path(binding.__file__))==BINDING_SHA and p.sha(PARSER)==PARSER_SHA,
        'Unchanged reviewed binder and installed parser source required')
    contract=load(LAB/'configs/evaluation_contract_v2.json')
    require(any(t['task_number']==19 and t['instance_id']=='rich_4070'
        for cluster in contract['partitions']['train'] for t in cluster['tasks']),
        'Current evaluation contract TRAIN role required')
    row=m['episodes'][index];run=MANIFEST.parent/'group'/('attempt_%02d_seed_%d'%(index,SEEDS[index]))
    require(row['argv'][row['argv'].index('--output-dir')+1]==str(run),'Original attempt namespace differs')
    names=('collection_attempt_result_v1.json','result.json','parent_owned_Docker_cleanup_v1.json',
        'collection_effective_attempt_bound_v2.json','collection_actual_runner_wall_v2.json',
        'server_config.json','actual_http_calls.jsonl','training_calls.jsonl','context_requests.jsonl',
        'actual_tokenizer_calls_v2.jsonl','trajectory.json','controller.log')
    raw_pins={str(run/name):p.sha(run/name) for name in names}
    original,raw=load(run/names[0]),load(run/names[1])
    terminal_gate(index,row,run,original,raw,load(run/names[2]),load(run/names[3]),load(run/names[4]))
    missing=[name for name in OPTIONAL_COMPACTION_FILES if not (run/name).exists()]
    require(not missing or raw.get('context_management',{}).get('summary_count')==0,
        'Positive-summary captures require every compaction artifact')
    raw_pins.update({str(run/name):None if name in missing else p.sha(run/name)
        for name in OPTIONAL_COMPACTION_FILES})
    captured=frozen.previous._validate(row,run,m,Probe)
    captured.update(frozen.compaction_evidence(run))
    absent_compaction_gate(raw,captured,missing)
    ids=[call['request_id'] for call in captured['actual_HTTP_raw_and_all3PP_joins']]
    require(len(set(ids))==len(ids),'Original request identity reused within attempt')
    links=native_source_links(captured['actual_HTTP_raw_and_all3PP_joins'],m)
    require(all((p.sha(Path(path)) if Path(path).exists() else None)==digest
        for path,digest in raw_pins.items()),
        'Original raw artifact bytes changed during CPU recovery')
    sources={str(Path(module.__file__)):p.sha(Path(module.__file__))
        for module in (frozen,binding,probe,frozen.previous,frozen.actor,frozen.projection)}
    sources[str(Path(__file__))]=p.sha(Path(__file__));sources[str(PARSER)]=PARSER_SHA
    return {'kind':'long32k_train_K6_terminal_capture_CPU_recovery_v1',
        'status':'original_terminal_capture_rejoined_CPU_only','attempt_index':index,'seed':SEEDS[index],
        'task_number':19,'instance_id':'rich_4070','partition':'train','legacy_partition':'development_excluded',
        'original_collection_attempt_result':original,'original_collection_status':original['status'],
        'original_failure_counted':original['failure_counted'],'failure_counted':original['failure_counted'],
        'original_runner_status':raw['status'],'resolved':captured['resolved'],'reward':int(captured['resolved']),
        'output_directory':str(run),'captured_episode':captured,'native_capture_source_links':links,
        'original_manifest':{'path':str(MANIFEST),'sha256':MANIFEST_SHA},
        'original_raw_artifact_sha256':raw_pins,'original_absent_compaction_artifacts':missing,
        'recovery_source_sha256':sources,
        'installed_parser_source':{'path':str(PARSER),'sha256':PARSER_SHA,'lines':[1068,1092],
            'limit':'Pinned installed current source; no retroactive import hash claim.'},
        'raw_artifacts_preserved':True,'all_six_original_attempts_still_denominator':True,
        'retry_count':0,'optimizer_admission':False,'canonical_matched_policy_qualified':False,
        'learning_gain_or_summary_fidelity_qualified':False,'whole_K6_training_admission':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,choices=range(6));parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if args.attempt is None and args.output is None:
        print(json.dumps({'mode':'dry_CPU_recovery_plan','actual_validation_executed':False,
            'explicit_attempt_and_create_only_report_output_required':True,'optimizer_admission':False}))
        return
    require(args.attempt is not None and args.output is not None,'Explicit attempt and output are both required')
    output=args.output.absolute()
    require(output.parent.resolve()==LAB/'reports' and not output.exists() and not output.is_symlink(),
        'Create-only additive lab report required')
    result=recover(args.attempt);p.create(output,result)
    print(json.dumps({'status':result['status'],'attempt_index':args.attempt,
        'original_status':result['original_collection_status'],'reward':result['reward'],
        'actual_HTTP_requests':result['captured_episode']['actual_HTTP_requests'],
        'actual_compactions':result['captured_episode']['actual_compactions'],
        'output':str(output),'sha256':p.sha(output),'optimizer_admission':False}),flush=True)


if __name__=='__main__':main()
