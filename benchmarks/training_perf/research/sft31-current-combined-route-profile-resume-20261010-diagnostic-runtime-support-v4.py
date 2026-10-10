"""Support V4: admitted whole-output8GiB stat guard and exact closed-source reuse."""
import hashlib
from pathlib import Path
_h4=Path(__file__).resolve().parent
_p4='sft31-current-combined-route-profile-resume-20261010-'
_old4=_h4/(_p4+'diagnostic-runtime-support-v3.py')
_raw4=_old4.read_bytes()
if hashlib.sha256(_raw4).hexdigest()!='6355d3d00cfe0c2601e7f83d7efe1609d1da505e8c3ddbfe19a5497dfb5791f2':raise ValueError('Frozen support3 control')
_original4=_raw4.decode()
_changes4=[('_source3=_original3', '_changes3+=((\'_source2 = _original2\', \'_changes2.append((\\\'            reader._profile_runtime_source = source\\\', \\\'            source = change(source, [("artifacts<=2**30,\\\\\\\'1GiB final artifacts\\\\\\\'", "artifacts<=8*2**30,\\\\\\\'8GiB final diagnostic artifacts\\\\\\\'")])\\\\n            reader._profile_runtime_source = source\\\'))\\n_source2 = _original2\'),)\n_source3=_original3'), ("_name2 + '-v3.json'", "_name2 + '-v4.json'")]
_source4=_original4
for _before4,_after4 in _changes4:
    if _source4.count(_before4)!=1:raise ValueError('One exact support4 cap/identity seam')
    _source4=_source4.replace(_before4,_after4,1)
_inverse4=_source4
for _before4,_after4 in reversed(_changes4):
    if _inverse4.count(_after4)!=1:raise ValueError('One exact support4 inverse')
    _inverse4=_inverse4.replace(_after4,_before4,1)
if _inverse4!=_original4:raise ValueError('Whole frozen support3 cap/identity inverse')
_name4=__name__
try:
    __name__='private_support4_definitions_before_physical_entry'
    exec(compile(_source4,__file__+':whole_frozen_support3_cap_identity_inverse','exec'),globals())
finally:__name__=_name4
REUSED_SOURCE=dict(path=str(H/(PREFIX+'diagnostic-source-closure-v3.json')),bytes=374768,sha256='e514fd1a19516b8c14e57269891c796b7b0dad0bb52248979d273a9fe72eba78')
REUSED_C0_SHA='f56bfadb85f48644cb02002f353af5214667de2bf0588d1e8dd8c08aa67ff2ff'
_load4=load
_review_gate4=review_gate

def reused_source_close(review,meta,plan,manifest,job,receipt):
    require(review['reused_source_archive']==REUSED_SOURCE,'Exact retained successful source3 receipt before metadata reuse')
    archive=meta.pinned(REUSED_SOURCE)
    registry=hashlib.sha256(json.dumps(manifest['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    current_receipt=meta.pins[str((job/'receipt.json').resolve())]
    require(archive['schema']=='root_actual_training_source_archive_closure_v1' and archive['passed'] is True
        and archive['current_and_archived_sources_closed'] is True and archive['AP']==review['GPU_AP']==ADMITTED_REFS['GPU_AP']
        and archive['MF']==review['GPU_MF']==ADMITTED_REFS['GPU_MF'] and archive['source_registry_sha256']==registry
        and archive['source_count']==len(manifest['source_sha256'])==662
        and archive['executed_training_source_sha256']==plan['source_check']['executed_training_source_sha256']==TENSOR_SHA
        and archive['actual_receipt']==current_receipt and current_receipt['sha256']==REUSED_C0_SHA
        and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt.get('timed_out') and not receipt.get('resource_violation')
        and plan['job_label']==job.name and manifest['source_sha256'][str(H/(PREFIX+'controller-v6.py'))]==CONTROLLER_SHA,
        'Exact AP6/MF6/tensor/controller/C0 and complete source registry in closed source3')
    require(meta.source_pass.bytes==0,'No actual source/archive pass in the reuse phase')
    result=dict(archive)
    result.update(reused_source_archive=REUSED_SOURCE,source_archive_bytes_this_invocation=0,
        historical_source_archive_measurement_preserved=True)
    return result

def load():
    reader,runtime,helpers,source_close,controller,worker=_load4()
    reader._provider_bytes+=len(_raw4)
    require(reader._profile_runtime_source.count("artifacts<=8*2**30,'8GiB final diagnostic artifacts'")==1
        and "artifacts<=2**30,'1GiB final artifacts'" not in reader._profile_runtime_source,
        'Actual composed runtime final artifact cap equals admitted wholeworker8GiB')
    return reader,runtime,helpers,reused_source_close,controller,worker

def review_gate(review,reader,meta):
    _review_gate4(review,reader,meta)
    require(review['reused_source_archive']==REUSED_SOURCE,'Exact root reviewed source reuse dependency')

if __name__=='__main__':main()
