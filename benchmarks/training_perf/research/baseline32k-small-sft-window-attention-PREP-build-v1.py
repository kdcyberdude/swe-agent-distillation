"""Held metadata/source preparation; no model or retained tensor payload reads."""
import json
from pathlib import Path
import sys

worker=__import__('baseline32k-small-sft-window-attention-worker-v1')
HERE=worker.HERE


def build():
    proposal=worker.read(HERE/(worker.PREFIX+'proposal-v1.json'))
    fixture=proposal['retained_fixture'];path=Path(fixture['path'])
    worker.require(worker.stable_stat(path)==fixture['stat'],'Retained stat still matches earned header inspection')
    metadata=worker.read(fixture['metadata_path'])
    worker.require(worker.sha(fixture['metadata_path'])==fixture['metadata_sha256'],'Earned represented fixture metadata')
    capture=path.parents[3]
    provenance=[capture/'receipt.json',capture/'worker/result.json',capture/'worker/rank2.json',
        capture/'code/attention_capture.py',capture/'code/sft.py']
    receipt,result,rank=(worker.read(p) for p in provenance[:3])
    row=next(r for r in rank['rows'] if r['repetition']==2)
    worker.require(receipt['exit_code']==0 and receipt['finished_utc'] and result['captured_repetition']==2
        and result['attention']=='eager' and rank['rank']==2 and row['input_tokens']==8166
        and row['batch_index']==1 and row['batch_sha256']==metadata['source_batch_sha256']
        and result['measurement_scope']['batch_sha256'][1]==metadata['source_batch_sha256']
        and receipt['source_sha256']['attention_capture.py']==worker.sha(provenance[3]),
        'Actual closed older native capture/source/batch/rank incoming provenance')
    native=worker.read(HERE/'baseline32k-large-attention-fused-op-integration-PREP-v1.json')
    sources=dict(proposal['source_sha256'])
    for name in ('screen','worker','controller','root','PREP-build','packet-CPUproof'):
        p=HERE/(worker.PREFIX+name+'-v1.py');sources[str(p)]=worker.sha(p)
    sources[str(HERE/(worker.PREFIX+'proposal-v1.json'))]=worker.sha(HERE/(worker.PREFIX+'proposal-v1.json'))
    sources[fixture['metadata_path']]=fixture['metadata_sha256']
    sources.update({str(p):worker.sha(p) for p in provenance})
    # Actual imported local endpoint closure, not copied whole wrappers.
    for module in list(sys.modules.values()):
        if getattr(module,'__file__',None):
            p=Path(module.__file__).resolve()
            if p.is_relative_to(HERE) and p.suffix=='.py':sources[str(p)]=worker.sha(p)
    return dict(schema='baseline32k_small_native_window_operation_PREP_v1',default_off=True,dispatch_allowed=False,
        job_label='baseline32k-small-SFT-native-window8166-AD102-v1',cohort='historical8166_E2B_local_numerical_only',
        reserved_gpus=list(range(6)),active_compute_physical_gpu=2,physical6_excluded=True,
        GPU_UUIDs=native['GPU_UUIDs'],execution=worker.EXECUTION,timeout_seconds=120,
        policy=worker.screen.POLICY,cost=worker.screen.LIMITS,
        fixture_manifest=dict(path=fixture['metadata_path'],sha256=fixture['metadata_sha256']),
        fixture_metadata=metadata,fixture_header=fixture['header'],
        fixture_payload=dict(path=fixture['path'],bytes=fixture['bytes']),payload_bytes=fixture['bytes'],
        fixture_stable_stat={fixture['path']:fixture['stat']},payload_SHA_unknown_until_root_stream=True,
        input_identity_scope='Only original compact metadata/header/stat observed by preparation. Root streams actual full payload once and pins SHA in hashed source review; worker checks sameSHA on loading before GPU arithmetic.',
        original_capture_provenance=dict(outer_receipt=dict(path=str(provenance[0]),sha256=worker.sha(provenance[0])),
            retained_native_result=dict(path=str(provenance[1]),sha256=worker.sha(provenance[1])),
            rank2_rows=dict(path=str(provenance[2]),sha256=worker.sha(provenance[2])),metadata_source_sha256=metadata['source_sha256'],
            source_batch_sha256=metadata['source_batch_sha256'],source_preupdate_adapter_sha256=metadata['source_preupdate_adapter_sha256'],
            source_repetition=2,source_batch_index=1,prior_full_capture_receipt_not_located=False),
        reference='One new independent tiledFP32 on unchanged representedBF16 QKV/incoming. Saved oldeager BF16 output is not a higher-precision oracle.',
        incoming_layout='Retained denseBTHD; original gradient strides unknown. Same dense layout for every family.',
        source_sha256=sources,source_proof={str(HERE/(worker.PREFIX+'CPUproof-v1.json')):worker.sha(HERE/(worker.PREFIX+'CPUproof-v1.json'))},
        decision=proposal['decision'],runtime_or_numerical_qualified=False,current32K_MFU_qualified=False,
        root_review_and_all6_exclusive_required=True,packages_or_model_downloads=False)


if __name__=='__main__':
    print(json.dumps(dict(default_off=True,payload_reads=False,GPU_calls=0)))
