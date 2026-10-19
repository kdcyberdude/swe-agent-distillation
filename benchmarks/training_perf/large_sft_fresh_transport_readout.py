"""Audit fixed-program memory/wire proofs; no model fit or MFU admission."""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_six_document_KV_probe as memory
    from . import large_sft_local_range_qualification_readout as packets
    from . import large_sft_overlap_wire_schedule as compiler
except ImportError:
    import large_sft_six_document_KV_probe as memory
    import large_sft_local_range_qualification_readout as packets
    import large_sft_overlap_wire_schedule as compiler


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def memory_rank(report,plan,rank):
    case=plan['cases'][rank];physical=case['physical_bundles']*8*memory.memory.PAGE
    assert report['rank']==report['device_index']==case['physical_gpu']==rank and report['passed']
    assert report['source_sha256']==plan['source_sha256'] and report['page_mapping']==case['page_mapping']
    operations=list(memory.operations(case['sequence']))
    assert report['actual_schedule']==[list(row) for row in operations]
    expected=[(cycle,doc,start,end,step) for cycle in range(2)
        for step,(phase,doc,start,end) in enumerate(operations) if phase=='backward']
    actual=[tuple(row[key] for key in ('cycle','document','start','end','schedule_step')) for row in report['checks']]
    assert len(expected)==384 and actual==expected and all(row['different_coordinates']==0 for row in report['checks'])
    assert report['external_physical_bytes']==physical and report['reserved_virtual_bytes']==memory.memory.ARENA
    granularity=report['minimum_granularity'];assert 0<granularity<=memory.memory.PAGE and memory.memory.PAGE%granularity==0
    assert report['physical_page_acquires']==report['physical_page_releases']==report['stale_owner_checks']==192
    assert report['stream_ordered_reuses']==192-case['physical_bundles'] and report['pending_read_reuses']>0
    assert report['peak_live_page_bundles']==case['physical_bundles'] and report['rolling_mapping_API_calls']==0
    assert report['live_storage_cleanup_rejected'] and report['all_mappings_handles_and_reservations_released']
    assert report['external_physical_bytes_after_cleanup']==0
    assert 0<report['peak_Torch_reserved_plus_external_bytes']<=plan['GPU_cap_bytes']
    assert 0<report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
    assert not report['full_model_memory_admitted'] and not report['MFU_qualified']
    return dict(rank=rank,backward_prefix_checks=384,physical_bundles=case['physical_bundles'],all_resources_released=True)


def closed(directory):
    directory=Path(directory);job=read(directory/'job.json');launch=read(directory/'launch.json');receipt=read(directory/'receipt.json')
    assert sha(directory/'job.json')==launch['job_sha256'] and job['source_sha256']==launch['source_sha256']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
    for name,digest in job['source_sha256'].items():assert sha(directory/'sources'/digest)==digest,name
    def pinned(path):
        key=str(Path(path));return directory/'sources'/job['source_sha256'][key] if key in job['source_sha256'] else Path(path)
    def reference(record):
        path=pinned(record['path']);assert sha(path)==record['sha256'];return read(path)
    def sources(value):
        for name,digest in value['source_sha256'].items():assert sha(pinned(name))==digest,name
    position=job['command'].index('--plan')+1;plan=read(pinned(job['command'][position]));sources(plan)
    root=directory/'worker';report=read(root/'result.json')
    assert report['complete'] and report['passed'] and report['source_sha256']==plan['source_sha256']
    assert not report['model_admitted'] and not report['MFU_qualified']
    assert [row['mode'] for row in report['children']]==['memory','wire']
    assert all(row['exit_code']==0 and Path(row['path'])==root/row['mode'] for row in report['children'])
    memplan=reference(plan['memory_plan']);wireplan=reference(plan['wire_plan']);sources(memplan);sources(wireplan)
    program=reference(wireplan['wire_programs']);compiled=program['records'][wireplan['wire_record']]['compiled']
    assert compiler.drain(compiled)['complete']
    memories=[];wires=[]
    def payload(record):assert sha(record['path'])==record['sha256']
    for rank in range(6):
        memory_report=read(root/'memory'/f'rank{rank}'/'result.json');wire_report=read(root/'wire'/f'rank{rank}'/'result.json')
        memories.append(memory_rank(memory_report,memplan,rank));wires.append(packets.wire(wire_report,wireplan,compiled,rank))
        payload(memory_report['base_pattern']);payload(wire_report['base_pattern'])
    assert sum(row['backward_prefix_checks'] for row in memories)==2304 and sum(row['packet_checks'] for row in wires)==3840
    return dict(schema='large_sft_fresh_transport_readout_v1',complete=True,passed=True,memory=memories,wire=wires,
        compiled_program=wireplan['wire_programs'],host_relay_policy=wireplan['host_relay_policy'],
        all_six_ranks_two_pass_memory_and_packet_words_exact=True,all_resources_and_workers_closed=True,
        original_default_NCCL_world_preserved=True,all_actual_buffers_expandable=True,
        source_verification='Immutablequeue-snapshottedsourceandplanbytes; actualpacketpatternbytesverifiedinplace.',
        auditor_source_sha256={str(Path(path).resolve()):sha(path) for path in [__file__,packets.__file__,memory.__file__,compiler.__file__]},
        model_memory_admitted=False,global_decoder_arithmetic_admitted=False,MFU_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
