"""Compact retained graph-operation closure; no tensor/GPU/DSO/archive reads."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = 'sft31-astra-current-attention-graph-resume-20261011-'
LABEL = 'sft31_astra_current_attention_graph_resume_20261011_gpu5_v1'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


class Reader:
    def __init__(self):
        self.total = {'source':0, 'metadata':0}
        self.refs = []
        self.cache = {}

    def read(self, path, kind='metadata', expected=None):
        path = Path(path)
        if path in self.cache:
            raw,ref=self.cache[path]
        else:
            before=path.stat();limit={'source':16*2**20,'metadata':8*2**20}[kind]
            assert path.is_absolute() and path.resolve()==path and 0<before.st_size<=limit
            assert self.total[kind]+before.st_size<=limit
            with path.open('rb') as stream:raw=stream.read(before.st_size+1)
            after=path.stat();sig=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
            assert sig(before)==sig(after) and len(raw)==before.st_size
            self.total[kind]+=len(raw)
            ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            self.refs.append(ref);self.cache[path]=(raw,ref)
        if expected is not None:assert ref==expected
        return raw

    def json(self,path,expected=None):
        return json.loads(self.read(path,expected=expected))


def validate_operation(value):
    assert value['schema']=='sft31_current_attention_graph_operation_v1'
    assert value['status']=='GRAPH_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'
    assert all(v is False for v in value['qualification'].values())
    assert [case['layer'] for case in value['cases']]==[0,1]
    for case in value['cases']:
        for name in ('native_vs_graph','native_vs_captured'):
            assert set(case[name])=={'Y','gQ','gK','gV'}
            assert all(row=={'finite':True,'exact':True} for row in case[name].values())
    for name in ('original_capture_input_strides_restored','native_graph_ledger_equal_to_logical_calls',
                 'native_graph_exact','input_copy_and_output_clone_in_timing','stream_elapsed_is_not_kernel_busy_time',
                 'changing_fixture_and_live_output_ownership_passed','capture_cost_amortization_and_training_fit_unknown',
                 'graph_cleanup_completed','output_valid_after_graph_close','independent_payload_hash'):
        assert value[name] is True,name
    assert value['capture_math_source_changed'] is False and value['retained_payload_read_passes']==1
    assert value['actual_graph_keys']==2 and value['logical_calls']=={'forward':10,'vjp':10}
    assert set(value['timing'])=={'forward','vjp'}
    timings={}
    for phase,timing in value['timing'].items():
        assert set(timing['samples'])=={'native','graph'}
        for arm,rows in timing['samples'].items():
            assert len(rows)==7
            for row in rows:
                assert set(row)=={'host_complete_ms','device_stream_elapsed_ms'}
                assert all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in row.values())
            for key in ('host_complete_ms','device_stream_elapsed_ms'):
                assert statistics.median(row[key] for row in rows)==timing['medians'][arm][key]
        for prefix,key in (('host','host_complete_ms'),('stream','device_stream_elapsed_ms')):
            ratio=timing['medians']['native'][key]/timing['medians']['graph'][key]
            assert math.isclose(ratio,timing[prefix+'_ratio_native_over_graph'],rel_tol=1e-14)
        timings[phase]=timing
    assert [row['phase'] for row in value['preparation']]==['forward','vjp']
    expected={}
    for prep in value['preparation']:
        assert prep['window']==1024 and prep['native_warmups']==2 and prep['captured_native_calls']==1
        assert math.isfinite(prep['seconds']) and prep['seconds']>0
        key=ast.literal_eval(prep['key'])
        assert key[0]==prep['phase'] and key[1]==1024 and len(key[2])==(3 if prep['phase']=='forward' else 4)
        for shape,stride,dtype,device in key[2]:
            assert 1627 in shape and dtype=='torch.bfloat16' and device=='cuda:0'
        assert 0<prep['allocated_bytes']<=prep['reserved_bytes']<=4*2**30
        for ledger,rows in prep['productive_ledger_delta'].items():
            out=expected.setdefault(ledger,{})
            for name,amount in rows.items():
                if type(amount) is int:out[name]=out.get(name,0)+amount*10
                else:
                    assert type(amount) is list
                    out.setdefault(name,[]).extend(amount*10)
    assert expected==value['graph_ledger']
    assert value['peak_GPU_allocated_bytes']>=max(row['allocated_bytes'] for row in value['preparation'])
    assert 0<value['peak_GPU_allocated_bytes']<=value['peak_GPU_reserved_bytes']<=4*2**30
    return timings


def close():
    started=time.monotonic();reader=Reader()
    job=reader.json(JOB/'job.json');launch=reader.json(JOB/'launch.json');receipt=reader.json(JOB/'receipt.json')
    operation=reader.json(JOB/'worker/attention-operation.json')
    assert receipt['label']==job['label']==LABEL and receipt['exit_code']==0
    assert receipt['reason']=='completed' and receipt['timed_out'] is False
    assert math.isfinite(receipt['wall_seconds']) and 0<receipt['wall_seconds']<180
    assert job['gpus']==receipt['gpus']==launch['gpus']==[5]
    assert job['cpu_threads']==job['worker_threads']==1 and job['max_ram_gib']==4
    assert job['max_gpu_memory_mib']=={'5':4096} and job['timeout_seconds']==180
    assert job['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert launch['source_sha256']==job['source_sha256']
    assert launch['job_sha256']==hashlib.sha256(reader.read(JOB/'job.json')).hexdigest()
    assert receipt['command']==launch['command']
    assert [part.replace('{output}',str(JOB/'worker')) for part in job['command']]==receipt['command']
    command=receipt['command'];plan_path=Path(command[command.index('--plan')+1]);plan_sha=command[command.index('--plan-sha')+1]
    plan_raw=reader.read(plan_path);assert hashlib.sha256(plan_raw).hexdigest()==plan_sha
    plan=json.loads(plan_raw)
    assert plan['job_label']==LABEL and plan['GPU_UUID']==operation['GPU_UUID']==launch['uuids'][0]
    assert operation['GPU_name']=='NVIDIA GeForce RTX 5090'
    assert operation['capture_metadata']==plan['capture_metadata'] and operation['capture_payload']==plan['capture_payload']
    capture=reader.json(plan['capture_metadata']['path'],expected=plan['capture_metadata'])
    timings=validate_operation(operation)
    # Current named source bytes must equal the launched map. Archive content
    # is not rehashed; named digest-addressed archive sizes are metadata-only.
    names=[HERE/(P+'operation-v1.py'),HERE/(P+'candidate-v1.py'),
           HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
           HERE/'sft31-current-first-local-attention-operation-root-prep-resume-20261011-operation-v2.py']
    source_pins={};archive_metadata=[];texts={}
    for path in names:
        raw=reader.read(path,'source');digest=hashlib.sha256(raw).hexdigest()
        assert job['source_sha256'][str(path)]==digest
        ast.parse(raw,filename=str(path));texts[path.name]=raw.decode();source_pins[str(path)]=digest
        archive=JOB/'sources'/digest
        assert archive.stat().st_size==len(raw)
        archive_metadata.append(dict(path=str(archive),bytes=len(raw),content_hash_not_recomputed=True))
    producer=texts[P+'operation-v1.py'];candidate=texts[P+'candidate-v1.py']
    assert "order=('native','graph') if index%2==0 else ('graph','native')" in producer
    assert 'for index in range(7)' in producer and 'end.synchronize()' in producer
    assert 'target.copy_(source)' in candidate and 'value.clone(memory_format=torch.preserve_format)' in candidate
    assert 'restore(self.native,before)' in candidate and 'entry[\'graph\'].reset()' in candidate
    assert 'graph.close()' in producer and 'First returned outputs survive changed-input graph replays' in producer
    records={record['name']:record for record in capture['tensors']}
    for prep in operation['preparation']:
        key=ast.literal_eval(prep['key']);components=('Q','K','V') if prep['phase']=='forward' else ('Q','K','V','gO')
        for component,(shape,stride,dtype,device) in zip(components,key[2]):
            for layer in (0,1):
                record=records[f'layer{layer}.{component}']
                assert tuple(record['shape'])==shape and tuple(record['stride'])==stride
    # Corrupt-record controls exercise independent result checks, not GPU math.
    failures=0
    for mutate in (lambda v:v['cases'][0]['native_vs_graph']['gQ'].update(exact=False),
                   lambda v:v['timing']['forward']['samples']['graph'].pop(),
                   lambda v:v['graph_ledger']['ledger'].update(forward_mm=0),
                   lambda v:v.update(peak_GPU_reserved_bytes=5*2**30),
                   lambda v:v.update(graph_cleanup_completed=False)):
        bad=json.loads(json.dumps(operation));mutate(bad)
        try:validate_operation(bad)
        except AssertionError:failures+=1
        else:raise AssertionError('Corrupt operation record accepted')
    result=dict(schema='sft31_current_attention_graph_independent_compact_readout_v1',passed=True,
        actual_job=LABEL,C0_exit_code=0,C0_wall_seconds=receipt['wall_seconds'],finished_utc=receipt['finished_utc'],
        native_graph_exact_finite_components=8,native_capture_exact_finite_components=8,
        actual_graph_keys=2,logical_calls=operation['logical_calls'],productive_ledger_recomputed=True,
        changing_fixture_live_clones_cleanup_and_postclose_output_verified=True,
        capture_preparation_seconds=sum(row['seconds'] for row in operation['preparation']),
        capture_preparation=operation['preparation'],timing=timings,
        timing_method='7 paired trials per phase, alternating native-first/graph-first; warmed original complete calls; event-end synchronized host completion; graph includes input copies and independent output clones; stream elapsed includes submission gaps and is not summed kernel-busy time',
        peak_GPU_allocated_bytes=operation['peak_GPU_allocated_bytes'],peak_GPU_reserved_bytes=operation['peak_GPU_reserved_bytes'],
        named_current_source_sha256=source_pins,source_archive_metadata=archive_metadata,
        archive_content_rehashed=False,full_transitive_source_archive_reviewed=False,
        capture_metadata_verified=plan['capture_metadata'],payload_identity_reused_from_producer=plan['capture_payload'],
        payload_bytes_read=0,actual_GPU_calls=0,new_framework_imports=0,corrupt_record_controls=failures,
        go='Bounded original graph-training integration preparation and root-admitted matched screen.',
        holds=['Global attention shapes and graph-key capacity','Capture amortization and full-training memory fit',
               'Training objective/gradient integration and held-out quality','E2E speed, useful MFU25pct and600productive seconds'],
        absolute_numerical_qualified=False,training_quality_qualified=False,E2E_performance_qualified=False,
        resource_receipt=dict(CPU=45,threads=1,RAM_limit_bytes=512*2**20,wall_limit_seconds=120,
            total_bytes=reader.total,reads=reader.refs,seconds=time.monotonic()-started,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    target=HERE/(P+'independent-readout-v1.json')
    with target.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:result[key] for key in ('passed','C0_wall_seconds','native_graph_exact_finite_components',
        'native_capture_exact_finite_components','capture_preparation_seconds','corrupt_record_controls','go','holds')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true');args=parser.parse_args()
    if not args.read:print('DEFAULT_OFF: compact retained metadata closure only')
    else:close()
