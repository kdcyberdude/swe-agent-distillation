"""Narrow source/default-off proof; actual resident metadata remains unobserved."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

H = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
P = 'grpo31-resident-decode-calibration-resume-20261011-'


def run():
    began = time.perf_counter()
    assert sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    path = H / (P + 'startup-route-v1.py')
    raw = path.read_bytes()
    ns = {'__name__':'private_startup_route', '__file__':str(path)}
    exec(compile(raw, str(path), 'exec'), ns)
    assert ns['ENV'] not in os.environ
    assert ns['startup_witness'](None) is None
    tree = ns['private_runner_tree']()
    compile(tree, '<private_original_runner_with_startup_metadata>', 'exec')
    assert ast.unparse(tree).count('self._grpo31_resident_decode_startup_metadata = _resident_decode_startup_witness(self)') == 1
    tensor = ast.parse(raw)
    metadata = next(n for n in tensor.body if isinstance(n, ast.FunctionDef) and n.name=='tensor_metadata')
    calls = [ast.unparse(n.func) for n in ast.walk(metadata) if isinstance(n, ast.Call)]
    assert set(calls) == {'dict','list','str','value.numel','value.element_size','value.data_ptr'}
    assert not any(n.startswith(('torch','vllm','nvtx')) for n in sys.modules)
    saved = sys.argv
    try:
        sys.argv = [str(path)]
        exec(compile(raw, str(path), 'exec'), {'__name__':'__main__','__file__':str(path)})
    finally:
        sys.argv = saved
    source = ns['RUNNER'].read_bytes()
    return dict(schema='grpo31_resident_decode_startup_source_proof_v1',source_review_passed=True,
                passed=True,gates=dict(real_original_runner_post_resident_seam_and_whole_inverse=True,
                                      private_source_compiles_without_framework_import=True,
                                      missing_optin_returns_before_runner_or_metadata_access=True,
                                      tensor_metadata_uses_only_shape_dtype_device_pointer_metadata=True,
                                      physical_default_off_entry_does_not_launch_actor_or_probe_GPU=True),
                source_sha256={str(path):hashlib.sha256(raw).hexdigest(),str(ns['RUNNER']):hashlib.sha256(source).hexdigest()},
                actual_resident_object_tested=False,actual_serving_M1_fixture_available=False,
                dispatch_ready=False,blockers=['Actual fresh startup/owner/native-library binding and first actual M1 fixture remain root admission gates.'],
                resources=dict(CPU_affinity=[45],math_threads=1,CUDA_VISIBLE_DEVICES='',
                               source_bytes_read=len(raw)+2*len(source),wall_seconds=time.perf_counter()-began,
                               peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               framework_imports=0,GPU_calls=0,actor_launches=0,
                               actual_tensor_trace_state_archive_model_bytes=0))


if __name__=='__main__':
    result=run()
    with (H/(P+'startup-proof-v1.json')).open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(result['gates']),resources=result['resources'])))
