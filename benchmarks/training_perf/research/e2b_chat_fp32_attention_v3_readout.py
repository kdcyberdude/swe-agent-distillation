"""Independent raw HTTP/sampler/terminal/native readout; stdlib only."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from e2b_actor_density_v1 import UUIDS,comparisons,sha
from e2b_actor_density_v6 import validate_head_witness
from e2b_actor_chat_entry_v1 import SERVING_SHA
from e2b_chat_fp32_attention_v1_protocol import (ARITHMETIC,DENSITY,captured_segment,validate_observed_density)
from e2b_owner_snapshot_v2 import QUERY,verified_graphics


def rpc(path):
    record=json.loads(path.read_text());raw=record['response_utf8']
    assert hashlib.sha256(raw.encode()).hexdigest()==record['response_sha256']
    result=json.loads(raw)['results'];assert len(result)==1
    return result[0]


def detailed(job):
    job=Path(job).resolve();started=time.monotonic();directory=job/'worker'
    receipt=json.loads((job/'receipt.json').read_text());launch=json.loads((job/'launch.json').read_text())
    manifest=json.loads((job/'job.json').read_text());record=json.loads((directory/'chat-density.json').read_text())
    assert manifest['source_sha256']==launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1]);packet=json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    original=packet['original_packet'];fixture=json.loads((job/'sources'/manifest['source_sha256'][original['inputs']]).read_text())
    assert launch['gpus']==receipt['gpus']==manifest['gpus']==record['gpus']==[0,2]
    assert launch['uuids']==[UUIDS[0],UUIDS[2]] and len(launch['cores'])==12 and launch['cores']==record['CPU_affinity']
    assert record['actor_cores']==launch['cores'][:8] and record['native_cores']==launch['cores'][8:]
    assert record['arithmetic_mode']==ARITHMETIC and record['optimizer_steps']==0 and record['GPU6_excluded']
    assert record['peak_RSS_bytes']<=64*2**30 and record['peak_added_GPU_memory_mib']['0']<=30000
    assert record['peak_added_GPU_memory_mib']['2']<=22528 and record['wholecycle_admission'] is False
    assert packet['density_thresholds_unchanged']=={'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10}
    head=None;observations=[]
    if (directory/'realized-head.json').exists():head=validate_head_witness(rpc(directory/'realized-head.json'),original)
    for row,case in zip(record['rows'],fixture['cases']):
        name=row['mode']+'-'+case['name'];raw=json.loads((directory/(name+'-http.json')).read_text())
        assert hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256'] and raw['HTTP_status']==200
        body,response=raw['request'],json.loads(raw['response_utf8']);terminal_path=Path(row['terminal_source'])
        terminal=json.loads(terminal_path.read_text());arm_path=directory/(name+'-arm.json');arm=rpc(arm_path)
        sampler_path=Path(row['sampler_source']);sampler=rpc(sampler_path)
        assert head and terminal['API_server_pid']==record['actor_pid'] and arm['worker_pid']==head['worker_pid']
        observer=Path(__file__).parent/'e2b_actor_chat_entry_v1.py'
        assert terminal['observer_source_sha256']==manifest['source_sha256'][str(observer)] and terminal['serving_source_sha256']==SERVING_SHA
        token_record=json.loads((directory/(name+'-tokenize.json')).read_text())
        assert hashlib.sha256(token_record['response_utf8'].encode()).hexdigest()==token_record['response_sha256']
        tokenized=json.loads(token_record['response_utf8']);assert tokenized['tokens']==case['input_ids'] and tokenized['count']==len(case['input_ids'])
        assert token_record['request']=={k:body[k] for k in ('model','messages','tools','chat_template_kwargs')}
        segment=captured_segment(body,response,terminal,case);assert segment==row['segment']
        scores=[v for v in segment['old_logprobs'] if v is not None];identity=row['identity']
        assert identity['arithmetic_mode']==ARITHMETIC and identity['sampler_contract']==DENSITY
        expected_alias='gemma-4-E2B-it' if row['mode']=='base' else original['adapter']['alias']
        expected_digest=None if row['mode']=='base' else original['adapter']['export']['safetensors_file_sha256']
        assert body['model']==identity['actor_alias']==expected_alias and identity['adapter_sha256']==expected_digest
        arm_record=json.loads(arm_path.read_text());sampler_record=json.loads(sampler_path.read_text())
        prompt_digest=hashlib.sha256(json.dumps(case['input_ids'],separators=(',',':')).encode()).hexdigest()
        assert arm_record['method']=='e2b_begin_distribution_witness' and arm_record['args']==[
            row['request_id'],prompt_digest,'' if row['mode']=='base' else expected_alias,
            '' if row['mode']=='base' else original['adapter']['directory'],512]
        assert sampler_record['method']=='e2b_take_distribution_witness' and sampler_record['args']==[row['request_id']]
        complete=validate_observed_density(witness=sampler,prompt_ids=case['input_ids'],
            returned_ids=segment['input_ids'][len(case['input_ids']):],old_logprobs=scores,
            finish_reason=terminal['finish_reason'],stop_reason=terminal['stop_reason'],seed=case['seed'],identity=identity,request_id=row['request_id'])
        assert row['actor_scores']==scores and row['generated_tokens']==len(scores)<=512 and row['prompt_tokens']==len(case['input_ids'])
        resident=None
        if row['mode']=='adapter':
            resident=rpc(directory/(name+'-resident.json'))
            assert resident in record['resident_witnesses'] and resident['actual_adapter_bytes_loaded'] and resident['actual_nonzero_B_bytes_loaded']
            assert resident['worker_pid']==head['worker_pid'] and resident['adapter_projection_count']==50 and resident['B_scaling']==2
            assert resident['adapter_sha256']==identity['adapter_sha256']==original['adapter']['export']['safetensors_file_sha256']
        observations.append({'mode':row['mode'],'case':case['name'],'prompt_tokens':len(case['input_ids']),
            'generated_tokens':len(scores),'requested_max_tokens':512,'engine_finish_reason':terminal['finish_reason'],
            'HTTP_finish_reason':response['choices'][0]['finish_reason'],'resum_segment_index':segment['resum_segment_index'],
            'request_id':row['request_id'],'raw_distribution_and_masks_verified':True,'terminal':complete,
            'resident_nonzero_adapter_bytes_verified':resident is not None})
    native=None;metrics=[]
    if (directory/'native.json').exists():
        native=json.loads((directory/'native.json').read_text())
        if 'native' in record:assert native==record['native']
        assert native['packet_sha256']==manifest['source_sha256'][str(packet_path)] and native['input_sha256']==sha(directory/'actual-chat-cases.json')
        assert native['arithmetic_mode']==ARITHMETIC and native['UUID']==UUIDS[2] and native['SM']==[8,9]
        assert native['CPU_affinity']==record['native_cores'] and native['original_body_flags']==[False,True,True,True] and native['body_flags_restored']
        assert native['optimizer_steps']==0 and native['wholecycle_admission'] is False and native['peak_reserved_bytes']<=21*2**30
        for row,scored in zip(record['rows'],native['rows']):
            comparison=comparisons(row['actor_scores'],scored['comparison']['native_teacher_forced_logprobs'])
            assert comparison==scored['comparison'] and scored['exact_selected_mask']==row['segment']['action_mask']
            assert scored['request_id']==row['request_id'] and scored['mode']==row['mode'] and scored['resum_segment_index']==row['segment']['resum_segment_index']
            length=len(row['segment']['input_ids']);calls=scored['attention_calls'];assert [c['layer_idx'] for c in calls]==list(range(35))
            for call in calls:
                dimension=512 if call['layer_idx']%5==4 else 256
                assert call['Q_shape']==[1,8,length,dimension] and call['K_shape']==call['V_shape']==[1,1,length,dimension]
                assert call['scale']==1. and call['dropout']==0. and call['mask_shape']==[1,1,length,length]
                assert call['GQA_groups']==8 and call['sliding_window']==(None if dimension==512 else 512)
            metrics.append({'mode':row['mode'],'case':row['case'],'comparison':comparison})
    numeric_supported=len(metrics)==2 and all(r['comparison']['passed'] for r in metrics)
    supported=numeric_supported and record['status']=='two_chat_density_pass' and receipt['exit_code']==0 and not receipt['timed_out']
    if record['status']=='two_chat_density_pass':assert supported
    session=packet['graphics_session'];session_path=Path(packet['graphics_session_source'])
    session_source=json.loads((job/'sources'/manifest['source_sha256'][str(session_path)]).read_text())
    assert session_source['graphics_session']==session
    assert verified_graphics(0,{'pid':session['pid'],'type':'G'},session,session,session_source['compute_snapshot'])
    graphics_events=[];events_path=directory/'graphics-session-checks.jsonl'
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            event=json.loads(line);compute=event['compute_snapshot']
            assert event['graphics_exception']==session and event['passed'] and compute['command']==QUERY
            raw_rows=[line.split(',') for line in compute['raw_stdout'].splitlines() if line.strip()]
            parsed=[{'pid':int(pid.strip()),'uuid':uuid.strip(),'memory_mib':memory.strip()} for pid,uuid,memory in raw_rows]
            assert parsed==compute['rows'] and len(parsed)==compute['row_count']
            assert compute['finished_wall_time_ns']>=compute['wall_time_ns']
            assert verified_graphics(event['gpu'],event['owner'],session,event['current_process_identity'],compute)
            graphics_events.append(event)
    stopped=record.get('actor_stopped_before_native',[])+record['stopped_owned_processes']
    owned={p['pid'] for p in stopped}
    for process in stopped:
        path=Path('/proc')/str(process['pid'])/'stat'
        if path.exists():assert int(path.read_text().rsplit(')',1)[1].split()[19])!=process['start_ticks']
    for i in ('0','2'):
        before={r['pid'] for r in record['baseline_resource_snapshot']['gpus'][i]['owners']}
        for owner in record['final_resource_snapshot']['gpus'][i]['owners']:
            assert owner['pid'] not in owned
            assert owner['pid'] in before or (i=='0' and owner['pid']==session['pid'] and owner['type']=='G')
    source=Path(__file__).resolve()
    overrides=list(original['actor_overrides']);index=overrides.index('--worker-extension-cls')
    overrides[index+1]='e2b_cycle_runtime_witness_v1.CycleWitness'
    actor_environment={**original['actor']['environment'],**original['actor_extra_environment'],
        'CUDA_VISIBLE_DEVICES':UUIDS[0],'PYTHONDONTWRITEBYTECODE':'1'}
    actor_recipe={'argv':record.get('actor_argv'),'math_overrides':overrides,
        'environment':actor_environment,'extra_environment':original['actor_extra_environment'],
        'terminal_observer_directory':str(directory/'engine-terminals'),
        'hash_scope':'Exact tested argv/explicit environment/math overrides; fresh observer output directory is recorded separately and excluded from static recipe hash.'}
    static_recipe={k:v for k,v in actor_recipe.items() if k!='terminal_observer_directory'}
    recipe_sha=hashlib.sha256(json.dumps(static_recipe,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    evidence_paths=[job/'job.json',job/'launch.json',job/'receipt.json',directory/'chat-density.json']
    evidence_paths+=list(directory.glob('*.json'))+list((directory/'engine-terminals').glob('*.json'))
    if events_path.exists():evidence_paths.append(events_path)
    evidence={str(p):sha(p) for p in sorted(set(evidence_paths))}
    resident_supported=any(o['mode']=='adapter' and o['resident_nonzero_adapter_bytes_verified'] for o in observations)
    report={'schema':'e2b_actual_chat_FP32_attention_independent_readout_v3','status':record['status'],
        'source_sha256':{str(p):sha(p) for p in (source,job/'job.json',job/'launch.json',job/'receipt.json',directory/'chat-density.json')},
        'arithmetic_mode':ARITHMETIC,'runtime_source_sha256':manifest['source_sha256'],'evidence_sha256':evidence,
        'qualified_graphics_session':session,'graphics_session_event_count':len(graphics_events),
        'graphics_session_source_sha256':manifest['source_sha256'][str(session_path)],
        'raw_record_source':{'path':str(directory/'chat-density.json'),'sha256':sha(directory/'chat-density.json')},
        'actor_recipe':actor_recipe,'actor_recipe_sha256':recipe_sha,
        'adapter_sha256':original['adapter']['export']['safetensors_file_sha256'],
        'adapter_export_source_sha256':original['adapter']['source_full_adapters_sha256'],
        'expected_rows':2,'completed_rows':len(metrics),'all_actions_captured':len(observations)==2,
        'engine_terminal_verified':len(observations)==2,'native_density_passed':numeric_supported,
        'resident_adapter_verified':resident_supported,'request_max_tokens':512,
        'source_pins_verified':len(manifest['source_sha256']),'observations':observations,'recomputed_density':metrics,
        'representative_two_chat_density_supported':supported,'both_raw_numerical_gates_passed':numeric_supported,
        'realized_FP32_head':head,'owned_cleanup_verified':True,
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'worker_seconds':record['worker_seconds'],
            'native_seconds':None if native is None else native['worker_seconds'],'scope':'Diagnostic captures/model loads, no performance claim'},
        'coverage':{'actual_chat_calls':len(observations),'scored_calls':len(metrics),'maximum_requested_output_tokens':512,
            'actual_fresh_compactor_runs':0,'real_reward_episodes':0,'GRPO_updates':0,'full_K6_cycles':0},
        'thresholds_unchanged':{'mean':.02,'max':.10},'wholecycle_quality_admission':False,
        'CPU_seconds':time.monotonic()-started}
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=args.job.resolve();report=detailed(job)
    code=job/'independent-chat-reader-v3';code.mkdir();source=Path(__file__).resolve()
    (code/source.name).write_bytes(source.read_bytes())
    path=job/'independent-chat-density-readout-v3.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'supported':report['representative_two_chat_density_supported'],
        'output':str(path),'metrics':report['recomputed_density']}))


if __name__=='__main__':main()
