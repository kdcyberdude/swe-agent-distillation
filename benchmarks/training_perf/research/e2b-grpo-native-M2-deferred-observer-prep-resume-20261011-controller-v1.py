"""Post-quiescence original compact HTTP score/terminal validation only."""
import copy
import hashlib
import json
import math
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-controller-v1.py'
OLD_SHA='eb2db5990c1494cd4cac3601d4cc0df040e2c070402671227a730dd865ead6f3'

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact original request/API/terminal semantics')
    m=ModuleType('_M2_passive_original_controller');m.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(m));return m

def operands():return original().operands()
def specs(rows,adapter_directory):return original().specs(rows,adapter_directory)

def diagnostic_gate(qualification,reference,record):
    rows=operands();old=original()
    require(set(reference)=={'path','bytes','sha256'} and Path(reference['path']).is_absolute()
        and 0<reference['bytes']<=16*2**20 and len(reference['sha256'])==64,'Exact bounded retained actual diagnostic prerequisite')
    old_prep=HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-preparation-v1.json'
    old_raw=old_prep.read_bytes()
    require(qualification['schema']=='e2b_original_K6_native_M2_root_diagnostic_qualification_v1'
        and qualification['passed'] is True and qualification['source_review_passed'] is True
        and qualification['C0_exit_code']==0 and qualification['leases_released'] is True
        and qualification['owned_cleanup_complete'] is True and qualification['original_request_pair_only'] is True
        and qualification['native_q_RNG_commit_validation_passed'] is True and qualification['actual_M2_progress_passed'] is True
        and qualification['native_sampler_arithmetic_changed'] is False and qualification['B1_fusion_installed'] is False
        and qualification['source_preparation']==dict(path=str(old_prep),bytes=len(old_raw),sha256=hashlib.sha256(old_raw).hexdigest())
        and qualification['provider_sha256']=='2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75'
        and set(qualification['request_readout'])=={'path','bytes','sha256'}
        and Path(qualification['request_readout']['path']).is_absolute()
        and 0<qualification['request_readout']['bytes']<=16*2**20,'Root-closed exact diagnostic pair, cleanup and prerequisite identity')
    require(record['schema']=='e2b_original_K6_native_M2_request_readout_v1'
        and record['decision']['two_original_requests_completed'] is True
        and record['decision']['native_M2_progress_screen_passed'] is True
        and record['observer_overhead_included'] is True,'Actual original native M2 diagnostic completed')
    witness=record['witness'];old.verify(witness,rows,record['HTTP'],record['native_terminals'],witness['worker_pid'])
    require(witness['actual_simultaneous_committed_decode'] and all(step['passed'] for request in witness['requests']
        for step in request['steps']+request['discarded_prefill_steps']),'All original neutral density/seed/commit diagnostics earned')
    return True

def verify(witness,rows,parsed,terminals,worker_pid):
    require(witness['schema']=='e2b_original_K6_native_M2_passive_host_witness_v1' and witness['worker_pid']==worker_pid
        and witness['restored'] is True and witness['native_failure'] is False
        and witness['provider_sha256']==hashlib.sha256((HERE/(PREFIX+'provider-v1.py')).read_bytes()).hexdigest()
        and witness['host_mapping_source_sha256']=='2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75'
        and witness['native_runner_sha256']=='87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51'
        and witness['native_sampler_arithmetic_changed'] is False and witness['B1_fusion_installed'] is False
        and witness['full_vocabulary_D2H_bytes']==witness['extra_tensor_item_bool_equal_hash_logsoftmax_calls']==
            witness['extra_generator_get_state_offset_calls']==0,'Passive source, no diagnostic tensor observation, exact restoration')
    calls=witness['calls'];requests=witness['requests']
    require(len(rows)==len(parsed)==len(terminals)==len(requests)==2 and [r['K6_index'] for r in requests]==[0,1]
        and 0<len(calls)<=1088 and [c['index'] for c in calls]==list(range(len(calls)))
        and all(c['native_sampler_called_once'] is True and c['generator_identity_follows_request'] is True
            and 1<=len(c['rows'])<=2 and len({r['request_id'] for r in c['rows']})==len(c['rows']) for c in calls),'All bounded native host rows')
    admitted_ids={r['internal_request_id'] for r in requests}
    require(all(r['request_id'] in admitted_ids for c in calls for r in c['rows']),'No foreign host row')
    for admitted,actual,response,terminal in zip(rows,requests,parsed,terminals):
        prompt,tokens,scores=original().original_parse_chat()(json.loads(admitted['request_utf8']),response,terminal)
        observed=[row for call in calls for row in call['rows'] if row['request_id']==actual['internal_request_id']]
        require(prompt==admitted['prompt_ids'] and actual['seed']==admitted['seed'] and actual['external_request_id']==admitted['external_request_id']
            and response['id']==actual['external_request_id'] and actual['prompt_ids_sha256']==admitted['prompt_ids_sha256']
            and actual['lora_alias']==original().MODEL and actual['max_steps']==512,'Original prompt/request/seed/adapter scope')
        require(actual['committed_sample_calls']==sum(not row['discard'] for row in observed)==len(tokens)
            and actual['discarded_prefill_calls']==sum(row['discard'] for row in observed)<=32,
            'Native committed output count joins returned tokens; discard remains native')
        require(all(math.isfinite(score) and score<=0 for score in scores),'Original compact selected raw-q finite')
    observed=any(len(c['rows'])==2 and all(r['decode'] and not r['discard'] for r in c['rows']) for c in calls)
    require(witness['actual_simultaneous_committed_decode'] is observed,'Actual batching geometry remains observed')
    return dict(two_original_requests_completed=True,actual_simultaneous_committed_decode=observed,
        native_M2_progress_screen_passed=observed,numerical_qualified=False,whole_cycle=False,training_quality_qualified=False,performance_comparable=False,
        passive_host_metadata_overhead_included=True,full_vocabulary_D2H_bytes=0,selected_raw_q_scope='Native HTTP API only; qualified diagnostic prerequisite separately bound')

if __name__=='__main__':print(json.dumps(dict(default_off=True,HTTP_calls=0)))
