"""Close original and primitive-mode allocator capability on both architectures."""
import hashlib
import json
from pathlib import Path

R=Path.cwd()
O=R/'benchmarks/results/training_perf/small_sft70_20261016'
Q=R/'benchmarks/results/training_perf/gpu_queue'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    rows=[]
    evidence={}
    for device,uuid in [(0,'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'),(2,'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445')]:
        directory=Q/f'jobs/small-sft70-native-add-primitive-GPU{device}-20261018-v1'
        receipt,job,launch=[read(directory/name) for name in ('receipt.json','job.json','launch.json')]
        assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
        assert job['gpus']==launch['gpus']==[device] and launch['uuids']==[uuid]
        assert launch['job_sha256']==sha(directory/'job.json')
        assert launch['source_sha256']==job['source_sha256']
        for name,digest in job['source_sha256'].items():
            assert sha(Path(name))==sha(directory/'sources'/digest)==digest
        path=O/f'native-add-primitive-GPU{device}-v1/result.json'
        data=read(path)
        assert data['passed'] and data['GPU_UUID']==uuid
        ready=read(O/'native-add-primitive-ready-CPU-v1/result.json')
        assert ready['passed']
        assert data['library_sha256']==ready['library_sha256']==sha(Path(ready['proof_root'])/'selective/selective.so')
        assert data['compressed_library_sha256']==sha(O/'compressed-pool-CPU-v1/build/compressed_pool.so')
        expected=['native_engine_0','native_engine_1','native_engine_2',
            'all_BF16_patterns_and_exclusions','MatrixArithmetic_primitive_and_exception',
            'actual_two_mode_attention_cache_context','nonreentrant_checkpoint','native_exception',
            'cross_stream_record_and_early_release']
        assert [item['label'] for item in data['scopes']]==expected
        for item in data['scopes']:
            c=item['counters']
            assert len(c)==8 and c[3]==c[4]>0 and c[5]==c[7]==0 and c[6]==1
        assert data['scopes'][3]['counters'][3]==1
        assert data['scopes'][4]['counters'][3]==2
        assert data['scopes'][5]['counters'][3]>=21
        cache=data['cache_replay']
        assert cache['cached_output_bytes']==0 and cache['cached_forward_calls']==cache['reused_forward_calls']==7
        callbacks=data['callbacks']
        assert all(not item['in_pool'] for item in callbacks[:4])
        selected=[item for item in callbacks if item['phase']=='engine_accumulated'][1:]
        assert len(selected)==3 and all(item['in_pool'] and item['thread']!=data['caller_thread'] for item in selected)
        assert data['native_reserved_peak']<=8*2**30
        for phase in ('before_close','final'):
            counters=data[phase]
            assert counters['verified_allocations']>0 and counters['peak_bytes']<=4*2**30
            assert all(counters[k]==0 for k in ('cleanup_errors','rejected_allocations','last_CUDA_status'))
        assert all(data['final'][k]==0 for k in ('live_bytes','live_allocations'))
        rows.append(dict(device=device,GPU_UUID=uuid,native_worker_coverage=True,
            selected_calls=[item['counters'][3] for item in data['scopes']],cache_replay=cache,
            private_peak_bytes=data['final']['peak_bytes'],native_reserved_peak=data['native_reserved_peak'],
            source_archives_verified=len(job['source_sha256']),wall_seconds=receipt['wall_seconds']))
        for p in (path,directory/'job.json',directory/'launch.json',directory/'receipt.json'):
            evidence[str(p)]=sha(p)
    value=dict(passed=True,rows=rows,evidence_sha256=evidence,
        scope='Original selective native-worker/rawBF16/filter/exception/checkpoint/cross-stream/cleanup capabilities plus native primitive routing under MatrixArithmetic and original two attention-cache modes. Native addition graph/arithmetic/worker and strict CAS/API zeroerror guards unchanged. No model945FP32/state400/combined23-30GiB/performance/quality/MFU qualification.')
    with (O/'native_add_primitive_capability_closed_v1.json').open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value),flush=True)
