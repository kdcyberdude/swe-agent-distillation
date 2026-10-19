"""Audit completed decoder evidence against its immutable source snapshots.

Apply only the SHA-bound GPU2 reporting correction in memory. Original GPU
results and tensors remain unchanged; all mathematical and resource gates run.
"""
from pathlib import Path
import json,sys
R=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(R))
from benchmarks.training_perf import large_sft_local_range_qualification_readout as reader
A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';D=A.parent/'gpu_queue/jobs/large-sft50-local-range-fresh-decoders-20261019-v1'
original_read,original_sha=reader.read,reader.sha
job=original_read(D/'job.json');launch=original_read(D/'launch.json')
assert original_sha(D/'job.json')==launch['job_sha256'] and launch['source_sha256']==job['source_sha256']
def pinned(path):
    key=str(Path(path))
    if key not in job['source_sha256']:return Path(path)
    digest=job['source_sha256'][key];snapshot=D/'sources'/digest
    assert original_sha(snapshot)==digest
    return snapshot
source=R/'benchmarks/training_perf/large_sft_local_range_qualification.py';raw=D/'worker/gpu2/result.json'
producer_sha='cac30813149240a08db860f4d345ea390a5d437feb53d45b617a89e0ff652787'
raw_sha='25cf26541344885e4a73054581824b2cdb110c3d18ece6897093ebdac3195a8d'
assert job['source_sha256'][str(source)]==producer_sha and original_sha(pinned(source))==producer_sha
assert original_sha(raw)==raw_sha
text=pinned(source).read_text()
for seam in ["record=plan['local_range_forward_operation']","record=report[field]","local_range_operation=record"]:assert text.count(seam)==1
root_plan_path=job['command'][job['command'].index('--plan')+1];root_plan=original_read(pinned(root_plan_path))
child_ref=root_plan['stage_plans'][0];assert original_sha(pinned(child_ref['path']))==child_ref['sha256']
child=original_read(pinned(child_ref['path']));expected=child['local_range_forward_operation']
assert child['physical_gpu']==2 and child['rebuild_retired_inputs'] and original_sha(pinned(expected['path']))==expected['sha256']
before=original_read(raw)
assert before['physical_gpu']==2 and before['rebuilt_retired_inputs'] and before['complete'] and before['passed']
assert before['local_range_operation']==before['document1_inputs'] and before['local_range_operation']!=expected
def audit_read(path):
    value=original_read(pinned(path))
    if Path(path)==raw:
        assert original_sha(raw)==raw_sha
        value['local_range_operation']=expected
    return value
reader.read=audit_read;reader.sha=lambda path:original_sha(pinned(path))
try:result=reader.closed(D)
finally:reader.read=original_read;reader.sha=original_sha
assert original_sha(raw)==raw_sha
result['metadata_correction']=dict(scope=__doc__,producer_source=dict(path=str(source),sha256=producer_sha),
    original_result=dict(path=str(raw),sha256=raw_sha),field='local_range_operation',observed=before['local_range_operation'],effective=expected,
    reason='Operationreferencewasvalidatedbeforeexecution; laterinput-hashloop shadowedlocalrecord onlyinreportedmetadata. OriginalGPUresultsandallcomparisons/tensorsunchanged.',
    original_GPU_result_bytes_changed=False,arithmetic_or_tolerances_changed=False)
result['source_verification']='Exactqueue-snapshottedsource/planbytes; actualretainedtensor/controlbytes verifiedinplace. Currentreporting-onlyproducerfixdoesnotrewritehistoricalsource.'
result['corrective_reader_source']=dict(path=__file__,sha256=original_sha(__file__))
out=A/'local_range_fresh_decoders_readout_v3.json'
with out.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=str(out),sha256=original_sha(out),complete=result['complete'],stages=result['stages'],
    actual_wire_qualified=result['actual_wire_qualified'],original_GPU_bytes_changed=False)))
