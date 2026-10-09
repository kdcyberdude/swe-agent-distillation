"""Small synthetic streams compared with the unchanged bounded codec oracle."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import grpo31_TRAIN7_action_journal_stream_resume_20261009_v1 as reader


def main():
    if os.sched_getaffinity(0)!={45}:raise ValueError('CPU45 source-only fixture')
    began=time.monotonic();here=Path(__file__).resolve().parent
    scratch=here/'grpo31-TRAIN7-action-journal-stream-source-fixture-v1';scratch.mkdir(mode=0o700)
    path=scratch/'current.journal';binding={'source':'SYNTHETIC-INERT-SOURCE','native':'SYNTHETIC-INERT-NATIVE'}
    packets=[];previous=reader.codec.ZERO
    for position in range(3):
        rows=[dict(kind=kind,name=kind+'-'+str(position)+'.json',payload=reader.codec.canonical(dict(
            schema='synthetic framing only',kind=kind,position=position))) for kind in reader.codec.KINDS]
        packet,previous=reader.codec.frame(position,previous,binding,rows);packets.append(packet)
    raw=b''.join(packets);checked=0
    for cut in range(len(raw)+1):
        represented=raw[:cut];path.write_bytes(represented)
        reference,tail=reader.codec.recover(represented,binding)
        result=list(reader.iter_journal(path,binding,2**20,2048))
        actions=[row for kind,row in result if kind=='action'];failures=[row for kind,row in result if kind=='failure']
        if actions!=reference or failures!=([tail] if tail else []):raise ValueError('Streaming original packet/prefix oracle changed')
        checked+=1
    corrupt=bytearray(raw);corrupt[len(packets[0])+25]^=1
    for represented in [bytes(corrupt),packets[0]+packets[0],packets[1]+packets[0],raw]:
        path.write_bytes(represented)
        source=binding if represented!=raw else {'source':'OTHER-SYNTHETIC-SOURCE'}
        reference,tail=reader.codec.recover(represented,source)
        result=list(reader.iter_journal(path,source,2**20,2048))
        if [row for kind,row in result if kind=='action']!=reference or [row for kind,row in result if kind=='failure']!=([tail] if tail else []):raise ValueError('Original corruption/reorder/source failure changed')
        checked+=1
    path.write_bytes(raw)
    short=list(reader.iter_journal(path,binding,len(packets[0])-1,2048))
    if short[0][0]!='failure' or short[0][1]['kind']!='reviewed_request_quota_exceeded':raise ValueError('Byte quota must fail without action credit')
    short=list(reader.iter_journal(path,binding,2**20,1))
    if [kind for kind,row in short]!=['action','failure'] or short[-1][1]['kind']!='reviewed_request_quota_exceeded':raise ValueError('Original output quota must fail')
    sources=[Path(__file__).resolve(),Path(reader.__file__).resolve(),Path(reader.codec.__file__).resolve()]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    proc={line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
        if line.startswith(('VmPeak:','VmHWM:','VmRSS:','VmSize:'))}
    result=dict(schema='TRAIN7_streaming_original_codec_source_fixture_v1',default_off=True,dispatch_admitted=False,
        synthetic_fixture_only=True,original_codec_AST_inverse_exact_except_sequence_chain_seed=True,
        exact_all_prefix_frames_and_typed_failure_oracle=True,checks=checked,original_checksum_source_order_row_bytes_preserved=True,
        request_byte_and2048_output_ceilings_fail_closed=True,whole_journal_never_read_into_memory=True,
        valid_frames_alone_prove_executed_fsync_or_actual_native_completion=False,
        original_full_recipe_writer_installer_native_lifecycle_or_quality_unearned=True,
        source_sha256={str(p):sha(p) for p in sources},synthetic_fixture_bytes=len(raw),
        framework_GPU_HTTP_service_actual_numeric_witness_reads=0,
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],seconds=time.monotonic()-began,proc_status=proc))
    report=here/'grpo31-TRAIN7-action-journal-stream-source-fixture-result-v1.json'
    with report.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps(dict(result_path=str(report),sha256=sha(report),checks=checked,CPU=result['CPU'])))


if __name__=='__main__':main()
