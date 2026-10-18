"""Admit two bounded primitive-filter capabilities only after the exact CPU gates."""
import hashlib
import json
from pathlib import Path
import sys

R=Path.cwd()
H=R/'benchmarks/training_perf'
O=R/'benchmarks/results/training_perf/small_sft70_20261016'
Q=R/'benchmarks/results/training_perf/gpu_queue'
sys.path.insert(0,str(H))
import gpu_queue

def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    # Resolve R from the lexical repository symlink; do not resolve through /alex.
    R=Path.cwd()
    assert (R/'benchmarks/training_perf/gpu_queue.py').is_file()
    H=R/'benchmarks/training_perf'
    O=R/'benchmarks/results/training_perf/small_sft70_20261016'
    Q=R/'benchmarks/results/training_perf/gpu_queue'
    prerequisite=[]
    for label in ('small-sft70-native-add-observer-replay-CPU-20261018-v2',
                  'small-sft70-native-add-primitive-ready-CPU-20261018-v1',
                  'small-sft70-native-add-primitive-CLI-CPU-20261018-v2'):
        path=Q/'jobs'/label/'receipt.json'
        value=read(path)
        assert value['exit_code']==0 and value['reason']=='completed' and not value['timed_out']
        prerequisite.append(path)
    ready=read(O/'native-add-primitive-ready-CPU-v1/result.json')
    assert ready['passed']
    cpu=Path(ready['proof_root'])
    assert cpu.is_relative_to(O)
    assert read(cpu/'result.json')['passed']
    rows=read(cpu/'replay/result.json')['rows']
    assert len(rows)==2 and rows[0]['counters'][3]==rows[1]['counters'][3]>0
    assert all(row['gradients_exact'] and row['counters'][5]==row['counters'][7]==0 and row['counters'][6]==1 for row in rows)
    assert rows[1]['cache']['cached_forward_calls']==rows[1]['cache']['reused_forward_calls']==7
    assert rows[1]['cache']['cached_output_bytes']==0
    raw=read(O/'native-add-observer-replay-CPU-v2/result.json')
    assert raw['passed'] and raw['rows'][1]['extra_nested_records']==42
    assert raw['rows'][1]['counters'][6]==3
    library=cpu/'selective/selective.so'
    assert sha(library)==read(cpu/'result.json')['selective_library_sha256']==ready['library_sha256']
    evidence=[*prerequisite,O/'native-add-primitive-ready-CPU-v1/result.json',cpu/'result.json',cpu/'replay/result.json',cpu/'selective/result.json',
        O/'native-add-observer-replay-CPU-v2/result.json',library,
        H/'small_sft_native_add_primitive.py',H/'small_sft_native_add_primitive_probe_v2.py',
        H/'small_sft_attention_cache23.py',R/'benchmarks/gpu_setup/flops.py',Path(__file__)]
    admitted=[]
    for device in (0,2):
        old=read(Q/f'jobs/small-sft70-native-add-pool-GPU{device}-20261018-v1/job.json')
        assert all(sha(Path(name))==digest for name,digest in old['source_sha256'].items())
        old.update(label=f'small-sft70-native-add-primitive-GPU{device}-20261018-v1',
            command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_native_add_primitive_probe_v2.py'),
                '--library',str(library),'--compressed-library',str(O/'compressed-pool-CPU-v1/build/compressed_pool.so'),
                '--output',str(O/f'native-add-primitive-GPU{device}-v1')],
            decision='After exact original+primitive CPU replay/nativecount/gradient/cache7/CLI/build gates pass, test unchanged native-worker/raw65536BF16/shape-dtype/exception/checkpoint/cross-stream original capability plus MatrixArithmetic and two original attention-cache modes. Skip only Python wrapper records before unchangedCAS+pool API/error guards. No concurrency/nested-pool/numericalcap change. Original8GiB native/backend4GiB/board9000MiB/2CPU2math4GiBhost90s. Standalone diagnostic only; no timing/model/MFU/quality promotion.')
        old['source_sha256'].update({str(path):sha(path) for path in evidence})
        manifest=O/f'native_add_primitive_GPU{device}_manifest_v1.json'
        assert not manifest.exists()
        manifest.write_text(json.dumps(old,indent=2)+'\n')
        admitted.append(str(gpu_queue.enqueue(Q,old)))
    (O/'native_add_primitive_GPU_admitted_v1.json').write_text(json.dumps(dict(admitted=admitted),indent=2)+'\n')
    print(json.dumps(admitted),flush=True)
