"""Append-only source audit correcting disk/counter/VRAM reserve scope."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v2 as reader
import grpo31_TRAIN7_action_journal_registration_CPU_fixture_resume_20261009_v1 as fixture
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v2 as writer

H=Path(__file__).resolve().parent
ROOT=H.parents[2]

def link(path):return {'path':str(Path(path).resolve()),'sha256':reader.sha(path)}

def main():
    reader.require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 source-only scope audit')
    began=time.monotonic()
    # Validate failed fsync semantics on the NEW registered request implementation,
    # without any native execution, numerical model input, fixture replay or GPU.
    scratch=H/'grpo31-TRAIN7-journal-registered-fsync-failure-source-fixture-v1';scratch.mkdir(mode=0o700)
    (scratch/'capture').mkdir(mode=0o700)
    binding=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',activation_nonce='SYNTHETIC-NONCE',
        policy_version='base',source_vector_sha256='1'*64,writer_source_sha256=writer.streamed_sha(writer.__file__))
    fault=writer.RequestJournals(scratch,lambda *args:None,binding,403570688,32*2**30)
    native='chatcmpl-registered-fsync-fault';fault.register_request(fixture.request(native))
    meta=fault.requests[native]
    raw=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',native_request_id=native,position=0,
        prompt_token_count=3,prompt_sha256=meta['registered_prompt_sha256'],policy_version='base',selected_token_id=17,current_native_logprob=-.5)
    name=fault.write('current-head-raw',native,0,raw);fault.write('worker',native,0,dict(raw,sampled_token_id=17))
    committed=dict(raw,raw_current_receipt=name,raw_current_receipt_sha256=reader.sha(scratch/'capture'/name))
    ctx=fault.contexts[native];saved=os.fsync
    def fail(fd):
        if fd==ctx['fd']:raise OSError('SYNTHETIC registered native action fsync failure')
        return saved(fd)
    os.fsync=fail
    try:
        try:fault.write('current-head-worker',native,0,committed)
        except OSError:pass
        else:raise ValueError('Failed actual fsync returned acknowledgement')
    finally:os.fsync=saved
    frames,tail=writer.codec.recover(ctx['path'].read_bytes(),ctx['binding'])
    reader.require(len(frames)==1 and tail is None and ctx['acked']==fault.total_actions==0 and len(ctx['pending'])==3
        and not (ctx['folder']/'completed.json').exists(),'Valid retained frame never proves successful executed fsync return')
    failures=[]
    for fn in (fault.require_committed_worker_return,lambda:fault.finish(native)):
        try:fn()
        except ValueError as exc:failures.append(str(exc))
        else:raise ValueError('Pending undurable native action accepted')
    os.close(ctx['fd'])
    launcher=ROOT/'grpo_workstation_lab/orchestration/lease_run.py'
    tree=ast.parse(launcher.read_text())
    systemd=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='systemd_command')
    text=ast.unparse(systemd)
    reader.require('disk_output_quota_gib' not in text and 'disk_free_min_gib' not in text,'Systemd resource builder emits no filesystem quota')
    launch=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='launch')
    diskchecks=[x for x in ast.walk(launch) if isinstance(x,ast.If) and 'free_gib' in ast.unparse(x.test)]
    reader.require(len(diskchecks)==1 and ast.unparse(diskchecks[0].test)=="free_gib < req['disk_free_min_gib'] + req['disk_output_quota_gib']",
        'Only prelaunch free-space allowance check in full lease launcher')
    supervisor=reader.worker.prepared(2)
    reader.require('systemd_command' in supervisor['launch_command'].__code__.co_names and 'launch' not in supervisor['launch_command'].__code__.co_names,
        'Original owned TRAIN service launches call systemd_command directly; full lease.launch disk test is bypassed')
    numeric=H/'grpo31_genuine_readout_v3_resume_20261008.py'
    reader.require("row['reserve_bytes']!=2*2**30" in numeric.read_text()
        and "row['conservative_free_at_peak_reserved_bytes']<2*2**30" in numeric.read_text(),
        'Original numeric2GiB reserve is GPU allocator free-headroom, not disk')
    result=dict(schema='TRAIN7_journal_scope_and_disk_admission_appendix_v1',status='SOURCE_SCOPE_CHECKS_AND_NEW_FSYNC_FAULT_PASS',
        original_V2_sources_and_preparations_untouched=True,
        source_counter_scope={'finite_bytes':32*2**30,'counted':['Three codec.KINDS staged JSON payloads','Framed journal bytes','Journal install/completion marker payloads'],
            'uncounted':['Original native terminal/other noncodec side receipts','Service logs/import/resident/cache outputs','Numeric observation stream and capacity snapshot',
                'Original PP3 SUMMARY service outputs','Original episode/HTTP/grader/Docker artifacts'],
            'whole_artifact_quota_enforced':False,'per_action_tree_scan_added':False,
            'postrun_reader_additionally_checks_ACTING_capture_plus_journal_bytes':True,
            'postrun_all_service_and_episode_artifact_highwater_measurement_pending':True},
        original_disk_output_quota_field={'meaning':'Declared free-space admission allowance, not enforced runtime filesystem quota',
            'generic_lease_launch_free_space_check':{'path':str(launcher),'line':diskchecks[0].lineno,'expression':ast.unparse(diskchecks[0].test)},
            'original_TRAIN_direct_systemd_command_bypasses_lease_launch_free_space_check':True,
            'original_ACTING_and_SUMMARY_declared_allowance_GiB_each':16,
            'V2_explicit_ACTING_declared_allowance_GiB':32,'V2_original_SUMMARY_allowance_GiB':16},
        original_numeric_scope={'GPU_allocator_reserve_bytes_unchanged':2*2**30,'numeric_disk_file_byte_limit_unchanged':960*2**20,
            'numeric_row_limit_unchanged':786432,'original_GPU_reserve_is_not_disk_reserve':True,
            'capacity_snapshot_disk_bytes_not_part_of_numeric_single_file_limit':True},
        prospective_root_disk_reservation={'ACTING_original_allowance_GiB':16,'additional_journal_and_staged_capture_GiB':32,
            'NEW_disk_contingency_for_numeric_snapshot_and_misc_GiB':2,'ACTING_conservative_total_GiB':50,
            'additional_original_SUMMARY_allowance_GiB':16,'combined_conservative_service_total_GiB':66,
            'episode_workspace_existing_bound_and_shared_disks_still_require_root_live_check':True,
            'no_runtime_filesystem_quota_or_actual_highwater_claim':True},
        controlled_schema_guards={'native_ID_UTF8_ceiling_bytes':256,'single_staged_record_bytes':4096,'triplet_total_bytes':8192,
            'engineering_fail_closed_guards_are_explicit':True,'no_general_arbitrary_client_ID_schema_theorem':True,
            'first_failed_schema_guard_produces_failure_without_action_credit':True,
            'original_policy_q_sampling_model_and_workload_limits_unchanged':True},
        new_registered_writer_failed_fsync_fixture={'synthetic_only':True,'valid_frame_count':1,'successful_fsync_ack_count':0,
            'total_credited_actions':0,'pending_staged_records':3,'completion_marker_absent':True,'worker_return_and_finish_rejections':failures},
        exact_source_links={str(p):reader.sha(p) for p in [Path(__file__).resolve(),launcher,numeric,Path(reader.__file__),Path(writer.__file__),Path(fixture.__file__),Path(reader.worker.__file__)]},
        CPU={'affinity':[45],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'seconds':time.monotonic()-began,
            'GPU_HTTP_service_framework_or_numeric_payload_reads':0,
            'proc_status':{line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))}})
    output=H/(reader.PREFIX+'-disk-counter-VRAM-scope-appendix-v1.json')
    with output.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    guide=json.loads((H/(reader.PREFIX+'-root-admission-guide-v3.json')).read_text())
    guide.update(schema='TRAIN7_original_epoch2_action_journal_root_admission_guide_v4',
        previous_guide=link(H/(reader.PREFIX+'-root-admission-guide-v3.json')),
        authoritative_disk_counter_and_VRAM_scope_appendix=link(output),
        source_counter_is_not_a_whole_artifact_quota=True,original_numeric_2GiB_reserve_is_VRAM=True,
        root_conservative_combined_service_disk_reservation_GiB=66,
        root_resource_review_should_include_live_disk_before_actual_dispatch=True)
    path=H/(reader.PREFIX+'-root-admission-guide-v4.json')
    with path.open('x') as stream:json.dump(guide,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps({'guide':link(path),'scope_appendix':link(output),'CPU':result['CPU']}))

if __name__=='__main__':main()
