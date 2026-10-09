"""Strict bounded streamed native-request/fsync audit; no completion from bytes alone."""
import hashlib
import json
from pathlib import Path
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v5 as writer
import grpo31_TRAIN7_action_journal_stream_resume_20261009_v2 as stream

require=writer.require
sha=writer.streamed_sha

def read_small(path):
    path=Path(path);require(path.is_file() and not path.is_symlink() and path.stat().st_size<=2**20,'Exact small owned JSON metadata')
    return json.loads(path.read_bytes())


def audit(binding,capacity,plan):
    actor=binding['acting'];artifact=Path(actor['artifact_root']);manifest=read_small(artifact/'manifest.json')
    runtime=read_small(artifact/'train7-action-journal-runtime-admission-v5.json')
    require(manifest['train7_action_journal_admission']=={'path':str(artifact/'train7-action-journal-runtime-admission-v5.json'),
        'sha256':sha(artifact/'train7-action-journal-runtime-admission-v5.json')}
        and runtime['root_authorized_once'] is True and runtime['schema']=='TRAIN7_per_request_action_journal_runtime_admission_v5',
        'Same actual original ACTING runtime authority')
    owner=actor['original_service_owner'];workers=actor['workers'];require(len(workers)==1,'One exact original PP1 native resident')
    worker=workers[0];resident=read_small(worker['resident_path']);pid=worker['pid']
    require(resident['pid']==pid and resident['invocation_id']==owner['invocation_id'] and resident['pp_rank']==0
        and sha(worker['resident_path'])==worker['resident_sha256'],'Original ACTING resident/epoch receipt')
    source_digest=hashlib.sha256(writer.codec.canonical(manifest['source_sha256'])).hexdigest()
    root=artifact/'action-journals';require(root.is_dir() and not root.is_symlink(),'Actual independent per-request journal inventory')
    terminals={}
    for path in (artifact/'capture').glob('terminal-*.json'):
        terminal=read_small(path);native=terminal['native_request_id']
        require(native not in terminals,'One original native terminal per independent request')
        terminals[native]=(path,terminal)
    requests=[];seen=set();total_actions=0;capture_bytes=0;journal_bytes=0;metadata_bytes=0;capacity_requests=0
    for folder in sorted(root.iterdir()):
        require(folder.is_dir() and not folder.is_symlink() and set(x.name for x in folder.iterdir())=={'install.json','actions.journal','completed.json'},
            'Every actual native request must be closed; no pending or foreign journal')
        installed=read_small(folder/'install.json');complete=read_small(folder/'completed.json');b=installed['binding'];native=b['native_request_id']
        require(native not in seen and b==complete['binding'] and folder.name=='request-'+str(pid)+'-'+hashlib.sha256(native.encode()).hexdigest()
            and b['pid']==pid and b['invocation_id']==owner['invocation_id'] and b['activation_nonce']==resident['boot_id']
            and b['policy_version']=='base' and b['service_manifest_sha256']==sha(artifact/'manifest.json')
            and b['source_vector_sha256']==source_digest and b['resident_receipt_sha256']==worker['resident_sha256']
            and b['runtime_admission_sha256']==sha(artifact/'train7-action-journal-runtime-admission-v5.json')
            and b['writer_source_sha256']==sha(writer.__file__)
            and b['installer_source_sha256']==runtime['installer']['sha256']
            and b['framing_source_sha256']==sha(writer.codec.__file__)
            and b['matched_fixed_call_qualification']==runtime['matched_fixed_call_qualification']
            and b['registered_prompt_sha256']==b['prompt_sha256'] and b['registered_prompt_token_count']==b['prompt_token_count'],
            'Each actual native request source/PID/invocation/activation/prompt/BASE chain')
        role=b['original_request_role'];cap=b['requested_max_output_tokens']
        require((role=='original_full_prefill_capacity' and cap==8 and b['capacity_ignore_eos'] is True and b['original_request_seed']==42
                and b['prompt_token_count']==32760)
            or (role=='original_ACTING_episode' and 0<cap<=2048 and b['capacity_ignore_eos'] is False
                and b['original_request_seed'] in plan['seeds'][2:]),'Original capacity and episode limits are distinct and unchanged')
        if role=='original_full_prefill_capacity':capacity_requests+=1
        require(complete['schema']=='TRAIN7_per_request_executed_fsync_completion_v1'
            and complete['native_request_id']==native and complete['pending_actions']==0
            and complete['complete_frame_alone_proves_fsync_return'] is False
            and complete['native_terminal_side_receipts_unchanged'] is True
            and 0<complete['successful_action_fsync_ack_count']<=cap
            and complete['journal_sha256']==sha(folder/'actions.journal'),
            'Executed same-invocation post-fsync completion marker required independently of valid frames')
        require(native in terminals,'Original native terminal side receipt required')
        terminal_path,terminal=terminals[native];tokens=terminal['generated_token_ids']
        count=0;tip=writer.codec.ZERO
        for kind,action in stream.iter_journal(folder/'actions.journal',b,runtime['per_request_journal_ceiling_bytes'],cap):
            require(kind=='action','Retain first malformed/partial/checksum/source failure; it earns no action')
            require(action['sequence']==count and count<len(tokens),'Exact contiguous original native terminal action coverage')
            records=[]
            for row in action['records']:
                path=artifact/'capture'/row['name']
                require(path.is_file() and not path.is_symlink() and path.stat().st_size==len(row['payload'])
                    and path.read_bytes()==row['payload'],'Every original contemporaneous materialized record byte retained')
                capture_bytes+=len(row['payload']);records.append(json.loads(row['payload']))
            raw,ordinary,committed=records
            require(raw['native_request_id']==ordinary['native_request_id']==committed['native_request_id']==native
                and raw['pid']==ordinary['pid']==committed['pid']==pid
                and raw['position']==ordinary['position']==committed['position']==count
                and raw['prompt_sha256']==ordinary['prompt_sha256']==committed['prompt_sha256']==b['prompt_sha256']
                and raw['prompt_token_count']==ordinary['prompt_token_count']==committed['prompt_token_count']==b['prompt_token_count']
                and raw['invocation_id']==committed['invocation_id']==b['invocation_id']
                and raw['actor_manifest_sha256']==committed['actor_manifest_sha256']==b['service_manifest_sha256']
                and raw['selected_token_id']==ordinary['sampled_token_id']==committed['selected_token_id']==tokens[count]
                and raw['current_native_logprob']==committed['current_native_logprob']
                and committed['raw_current_receipt']==action['records'][0]['name']
                and committed['raw_current_receipt_sha256']==hashlib.sha256(action['records'][0]['payload']).hexdigest(),
                'Original native token/CURRENT/raw-SHA/prompt/PID triplet and native terminal join')
            count+=1;tip=action['frame_sha256']
        require(count==len(tokens)==complete['successful_action_fsync_ack_count']
            and tip==complete['last_acknowledged_frame_sha256'],'Exact executed fsync count/tip and original native terminal coverage')
        seen.add(native);total_actions+=count;journal_bytes+=(folder/'actions.journal').stat().st_size
        metadata_bytes+=(folder/'install.json').stat().st_size+(folder/'completed.json').stat().st_size
        requests.append({'native_request_id':native,'role':role,'actions':count,'prompt_sha256':b['prompt_sha256'],
            'prompt_token_count':b['prompt_token_count'],'terminal':{'path':str(terminal_path),'sha256':sha(terminal_path)},
            'completion':{'path':str(folder/'completed.json'),'sha256':sha(folder/'completed.json')},'journal_bytes':(folder/'actions.journal').stat().st_size})
    inventory=0;all_bytes=journal_bytes+metadata_bytes
    for path in (artifact/'capture').iterdir():
        require(path.is_file() and not path.is_symlink(),'No foreign/symlink native capture file')
        all_bytes+=path.stat().st_size
        if any(path.name.startswith(kind+'-') for kind in writer.codec.KINDS):inventory+=1
    require(set(terminals)==seen and capacity_requests==1 and inventory==3*total_actions
        and total_actions<=786432 and all_bytes<=runtime['combined_capture_journal_ceiling_bytes'],
        'Full closed native-request inventory, original numeric ceiling and explicit combined artifact budget')
    return {'schema':'TRAIN7_original_epoch_per_request_executed_journal_audit_v1',
        'status':'ALL_ACTUAL_NATIVE_REQUESTS_SOURCE_FSYNC_TRIPLET_TERMINAL_JOINED','requests':requests,
        'total_actions':total_actions,'triplet_record_count':inventory,'combined_capture_journal_bytes':all_bytes,
        'source_bound_capacity_requests':capacity_requests,'native_HTTP_and_CURRENT_density_checks_remain_original':True,
        'selected_CURRENT_density_or_attempt_or_quality_admission_from_journal_alone':False}
