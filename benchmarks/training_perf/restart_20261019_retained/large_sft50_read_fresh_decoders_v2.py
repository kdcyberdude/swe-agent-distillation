"""One-time audit of the exact retired-input metadata shadowing defect.

Original GPU result files remain unchanged. Correct only the operation-reference
field in memory, then apply the unchanged strict decoder reader to all evidence.
"""
from pathlib import Path
import hashlib,json,sys
R=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(R))
from benchmarks.training_perf import large_sft_local_range_qualification_readout as reader
A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';D=A.parent/'gpu_queue/jobs/large-sft50-local-range-fresh-decoders-20261019-v1'
source=R/'benchmarks/training_perf/large_sft_local_range_qualification.py';raw=D/'worker/gpu2/result.json'
producer_sha='cac30813149240a08db860f4d345ea390a5d437feb53d45b617a89e0ff652787'
raw_sha='25cf26541344885e4a73054581824b2cdb110c3d18ece6897093ebdac3195a8d'
assert reader.sha(source)==producer_sha and reader.sha(raw)==raw_sha
job=reader.read(D/'job.json');assert job['source_sha256'][str(source)]==producer_sha
text=source.read_text()
for seam in ["record=plan['local_range_forward_operation']","record=report[field]","local_range_operation=record"]:assert text.count(seam)==1
root_plan=reader.read(Path(job['command'][job['command'].index('--plan')+1]));child_ref=root_plan['stage_plans'][0]
assert reader.sha(child_ref['path'])==child_ref['sha256'];child=reader.read(child_ref['path']);expected=child['local_range_forward_operation']
assert child['physical_gpu']==2 and child['rebuild_retired_inputs'] and reader.sha(expected['path'])==expected['sha256']
original=reader.read;before=original(raw)
assert before['physical_gpu']==2 and before['rebuilt_retired_inputs'] and before['complete'] and before['passed']
assert before['local_range_operation']==before['document1_inputs'] and before['local_range_operation']!=expected
def corrected_read(path):
    value=original(path)
    if Path(path)==raw:
        assert reader.sha(raw)==raw_sha
        value['local_range_operation']=expected
    return value
reader.read=corrected_read
try:result=reader.closed(D)
finally:reader.read=original
assert reader.sha(raw)==raw_sha and reader.sha(source)==producer_sha
result['metadata_correction']=dict(scope=__doc__,producer_source=dict(path=str(source),sha256=producer_sha),
    original_result=dict(path=str(raw),sha256=raw_sha),field='local_range_operation',
    observed=before['local_range_operation'],effective=expected,
    reason='Theinitialoperationreferenceisvalidatedbeforedecoderexecution. Rebuiltinputhashverificationlaterreuseslocalname record, overwritingonlythefinalreportedoperationreferencewithdocument1inputmetadata. Nooperation,comparison,tensor,resourcecaporresultbytesmodified.',
    original_GPU_result_bytes_changed=False,arithmetic_or_tolerances_changed=False)
result['corrective_reader_source']=dict(path=__file__,sha256=reader.sha(__file__))
out=A/'local_range_fresh_decoders_readout_v2.json'
with out.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=str(out),sha256=reader.sha(out),complete=result['complete'],stages=result['stages'],
    decoder_only=result['decoder_only'],actual_wire_qualified=result['actual_wire_qualified'],original_GPU_bytes_changed=False)))
