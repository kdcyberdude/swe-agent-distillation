"""Closed-job lineage for fresh global47/Doc2 arithmetic operands and samples."""
import hashlib
import json
import math
from pathlib import Path

try:
    from . import large_sft_fresh_attention_capture as producer
except ImportError:
    import large_sft_fresh_attention_capture as producer

oracle=producer.oracle


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def validate_manifest(report):
    total=32212;lineage=report['lineage']
    assert report['schema']=='large_sft_fresh_global47_attention_capture_v1'
    assert {k:lineage[k] for k in ('seed','repetition','document','layer','physical_gpu')}==dict(seed=7,repetition=0,document=2,layer=47,physical_gpu=4)
    assert report['positions']==oracle.positions(total) and report['query_heads']==[*range(8),*range(24,32)] and report['kv_heads']==[0,3]
    assert report['original_FP64_policy']==oracle.PREDECLARED_POLICY and report['additional_FP64_KV_groups']==[3]
    assert report['window'] is None and report['scale']==1. and report['dropout']==0.
    for name in ('all_forward_replay_Q_words_exact','canonical_CPU_storage','original_packet_strides_retained',
        'all_retained_operands_and_samples_finite','incoming_nonzero','native_frame_methods_restored','reset_warmup_only'):
        assert report[name] is True,name
    for name in ('measured_update_capture','frozen_weights_exported','arithmetic_qualified','MFU_qualified'):
        assert report[name] is False,name
    expected=dict(Q=[1,32,total,512],K=[1,4,total,512],V=[1,4,total,512],gO=[1,total,32,512])
    assert set(report['tensors'])==set(expected)
    for name,shape in expected.items():
        record=report['tensors'][name];stride=[math.prod(shape[i+1:]) for i in range(4)]
        assert record['shape']==shape and record['stride']==stride and record['dtype']=='torch.bfloat16'
        assert record['logical_bytes']==2*math.prod(shape)
    blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
    expected_packets=[('F',start,end) for start,end in blocks]+[('B',start,end) for start,end in reversed(blocks)]
    assert [(p['phase'],p['start'],p['end']) for p in report['source_packet_strides']]==expected_packets
    for packet in report['source_packet_strides']:
        assert set(packet['source_strides'])==({'Q','K','V'} if packet['phase']=='F' else {'Q','gO'})
        for stride in packet['source_strides'].values():assert len(stride)==4 and stride[-1]==1 and all(type(s) is int and s>=0 for s in stride)
    return None,total,4


def tensor_headers(path,expected):
    with Path(path).open('rb') as file:
        size=int.from_bytes(file.read(8),'little');assert 0<size<=16*2**20
        header=json.loads(file.read(size))
    header.pop('__metadata__',None);assert set(header)==set(expected)
    intervals=[]
    for name,shape in expected.items():
        row=header[name];assert row['shape']==shape and row['dtype']=='BF16'
        first,last=row['data_offsets'];assert last-first==2*math.prod(shape);intervals.append((first,last))
    intervals.sort();assert intervals[0][0]==0
    assert all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
    assert intervals[-1][1]==Path(path).stat().st_size-8-size


def load_capture(job,layer):
    job=Path(job);assert layer==47
    record,launch,receipt=(read(job/name) for name in ('job.json','launch.json','receipt.json'))
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert record['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert launch['job_sha256']==sha(job/'job.json') and launch['source_sha256']==record['source_sha256']
    for name,digest in record['source_sha256'].items():assert sha(job/'sources'/digest)==digest,name
    plan_path=record['command'][record['command'].index('--plan')+1]
    plan_digest=record['source_sha256'][plan_path];plan=read(job/'sources'/plan_digest)
    assert all(record['source_sha256'].get(name)==digest for name,digest in plan['source_sha256'].items())
    worker=job/'worker';summary=read(worker/'summary.json');rank=read(worker/'rank4.result.json')
    assert summary['passed'] and not summary['energy_capture_error'] and all(code==0 for code in summary['exit_codes'])
    assert rank['complete'] and rank['cleanup_complete'] and plan.get('seed',7)==7
    reference=rank['fresh_global47_attention_capture'];path=Path(reference['path'])
    assert path.resolve().is_relative_to(worker.resolve()) and sha(path)==reference['sha256']
    report=read(path);geometry=validate_manifest(report);lineage=report['lineage']
    assert lineage['source_plan_sha256']==plan_digest and lineage['initial_adapter_sha256']==rank['initial_adapter_sha256']
    assert lineage['fixture']==plan['fresh_fixture'] and sha(lineage['fixture']['path'])==lineage['fixture']['sha256']
    fixture=read(lineage['fixture']['path']);assert len(fixture['examples'][2]['input_ids'])==geometry[1]
    assert lineage['checkpoint_identity']==plan['checkpoint_identity']
    source=lineage['capture_source'];assert Path(source['path']).resolve()==Path(producer.__file__).resolve()
    assert record['source_sha256'][source['path']]==source['sha256']
    points=len(report['positions']);samples={name:[heads,points,512] for name,heads in (('Y',16),('gQ',16),('gK',2),('gV',2))}
    for name,meta in (*report['tensors'].items(),('samples',report['actual_model_samples'])):
        tensor=Path(meta['path']);assert tensor.resolve().is_relative_to(path.parent.resolve()) and sha(tensor)==meta['sha256']
        tensor_headers(tensor,samples if name=='samples' else {name:meta['shape']})
    evidence=[job/'job.json',job/'launch.json',job/'receipt.json',worker/'summary.json',worker/'rank4.result.json',path,
        job/'sources'/plan_digest,job/'sources'/source['sha256'],Path(lineage['fixture']['path'])]
    return report,geometry,{str(p):sha(p) for p in evidence},dict(initial_adapter_sha256=rank['initial_adapter_sha256'])
