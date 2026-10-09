"""Explicit ACTING startup installer; original native math and SUMMARY unchanged."""
import hashlib
import json
import os
from pathlib import Path
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v2 as source


def install():
    authority=Path(os.environ['GRPO_LAB_TRAIN7_ACTION_JOURNAL_ADMISSION']).resolve()
    plan=json.loads(authority.read_text())
    source.require(plan['schema']=='TRAIN7_per_request_action_journal_runtime_admission_v2'
        and plan['root_authorized_once'] is True and plan['acting_only'] is True
        and plan['policy_version']=='base' and plan['max_output_tokens_per_call']==2048
        and plan['original_capacity_output_tokens']==16384 and plan['unchanged_SUMMARY_PP3'] is True
        and plan['original_episode_seconds']==1800 and plan['original_max_steps']==60,
        'Explicit original bounded ACTING-only journal authority')
    for path,digest in plan['source_sha256'].items():
        source.require(source.streamed_sha(path)==digest,'Frozen writer/runtime/qualification source closure')
    import native_current_head_capture_v1 as head
    head.install()
    source.require(head._manifest['policy_version']=='base'
        and head._manifest['train7_action_journal_admission']=={'path':str(authority),'sha256':source.streamed_sha(authority)}
        and head._manifest['source_sha256'].get(str(Path(__file__).relative_to(head.source.ROOT)))==source.streamed_sha(__file__)
        and authority.parent==head._artifact,'Actual ACTING source/manifest authority identity')
    original_write=head.ordinary._write
    journals=None

    def obtain():
        nonlocal journals
        if journals is not None:return journals
        import vllm30_v2_activation_v5 as activation
        resident_path=head._artifact/'resident'/('resident-pp0-'+str(os.getpid())+'.json')
        resident=json.loads(resident_path.read_text())
        source.require(resident['pid']==os.getpid() and resident['pp_rank']==0
            and resident['boot_id']==activation.BOOT_ID and resident['invocation_id']==os.environ['INVOCATION_ID'],
            'Actual PP1 resident/activation identity before first journal request')
        binding=dict(pid=os.getpid(),invocation_id=os.environ['INVOCATION_ID'],activation_nonce=activation.BOOT_ID,
            policy_version='base',base_checkpoint_sha256=head.BASE_SHA,density_basis=head.BASIS,
            service_manifest_sha256=source.streamed_sha(head._artifact/'manifest.json'),
            source_vector_sha256=hashlib.sha256(source.codec.canonical(head._manifest['source_sha256'])).hexdigest(),
            writer_source_sha256=source.streamed_sha(source.__file__),installer_source_sha256=source.streamed_sha(__file__),
            framing_source_sha256=source.streamed_sha(source.codec.__file__),runtime_admission_sha256=source.streamed_sha(authority),
            resident_receipt_sha256=source.streamed_sha(resident_path),matched_fixed_call_qualification=plan['matched_fixed_call_qualification'])
        journals=source.RequestJournals(head._artifact,original_write,binding,plan['per_request_journal_ceiling_bytes'],
            plan['combined_capture_journal_ceiling_bytes'])
        return journals

    original_register=head.ordinary.register
    def register(runner,request):
        result=original_register(runner,request)
        if not head.ordinary.classify_request(request):obtain().register_request(request)
        return result
    head.ordinary.register=register
    def write(kind,native,position,receipt):
        if kind not in source.codec.KINDS and journals is None:return original_write(kind,native,position,receipt)
        return obtain().write(kind,native,position,receipt)
    head.ordinary._write=write
    original_postprocess=head.ordinary.capture_postprocess
    def committed(*args,**kwargs):
        result=original_postprocess(*args,**kwargs)
        if journals is not None:journals.require_committed_worker_return()
        return result
    head.ordinary.capture_postprocess=committed
    import vllm30_v2_resident_hook_v5 as resident
    original_finish=resident.after_request_finished
    def finished(runner,native):
        if journals is not None:journals.finish(native)
        return original_finish(runner,native)
    resident.after_request_finished=finished
