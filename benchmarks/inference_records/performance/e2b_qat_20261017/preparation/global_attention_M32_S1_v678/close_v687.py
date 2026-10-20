"""Retain and independently close the one device-free full-value compilation attempt."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    manifest = read(HERE/'CPU_job_v687.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    assert read(job/'job.json') == manifest
    receipt = read(job/'receipt.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and receipt['reason']=='completed'
    assert not receipt.get('resource_violation')
    for path,digest in manifest['source_sha256'].items():
        assert sha(Path(path))==digest and sha(job/'sources'/digest)==digest
    assert not manifest['gpus'] and manifest['kind']=='cpu'
    launch = read(job/'worker/launch.json')['command']
    assert '--runtime=runc' in launch and '--read-only' in launch and '--network=none' in launch
    assert 'CUDA_VISIBLE_DEVICES=' in launch and 'NVIDIA_VISIBLE_DEVICES=void' in launch
    assert not any(value=='--gpus' or value.startswith('--gpus=') for value in launch)
    assert '--cpus=1' in launch and '--memory=8g' in launch
    completion = read(job/'worker/completion.json')
    assert completion['exit_code']==0 and completion['CUDA_devices_requested'] is False
    work = Path(read(HERE/'compile_plan_v687.json')['work'])
    result = read(work/'result.json')
    assert result['compile_completed'] and result['CUDA_initialized'] is False
    assert not any(result[key] for key in ('numerical_qualified','performance_qualified','quality_qualified'))
    assert len(result['rows'])==4
    assert {(row['label'],row['arch']) for row in result['rows']} == {
        (label,arch) for label in ('M32_control','M32_S1_V512') for arch in (89,120)}
    test_log=job/'CPU_tests_v687.log'
    assert 'Ran 5 tests' in test_log.read_text() and test_log.read_text().rstrip().endswith('OK')
    artifacts = [work/'result.json']
    for row in result['rows']:
        assert row['shared_limit_bytes']==101376 and row['CUDA_module_loaded'] is False
        assert row['BF16_FP32_MMA_only']
        assert row['shared_fits']==(row['shared_bytes']<=101376)
        expected_options = dict(num_warps=4,num_stages=3) if row['label']=='M32_control' else dict(num_warps=4,num_stages=1)
        assert row['options']==expected_options
        assert row['grid']==[17,1]
        folder = work/f"{row['label']}_sm{row['arch']}"
        assert read(folder/'result.json')==row
        assert sha(folder/'attention.cubin')==row['cubin_sha256']
        ptx = (folder/'attention.ptx').read_text()
        target = 'sm_89' if row['arch']==89 else 'sm_120a'
        assert re.search(r'\.target\s+'+target+r'\b',ptx)
        mma = [line for line in ptx.splitlines() if 'mma.sync.' in line]
        assert mma and all('.f32.bf16.bf16.f32' in line for line in mma)
        artifacts.extend(folder/name for name in ('result.json','attention.cubin','attention.ptx','attention.ttgir'))
    fits = all(row['shared_fits'] for row in result['rows'])
    assert result['eligible_for_numerical_probe']==fits
    spec = importlib.util.spec_from_file_location('retain_closed_compile',HERE.parent/'retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    retained = archive.retain(manifest['label'],'runs_global_M32_S1_compile_CPU_v687',
        [(str(path),'compiler_outputs/'+str(path.relative_to(work))) for path in artifacts]+[(str(test_log),'CPU_tests_v687.log')])
    report = dict(passed=True,source_pins_verified=len(manifest['source_sha256']),receipt=receipt,
        compile_completed=True,GPU_devices_requested=False,compiled_module_loaded=False,
        four_explicit_target_specializations_verified=True,rows=result['rows'],
        all_shared_fits=fits,numerical_GPU_job_admitted=False,numerical_qualified=False,
        performance_qualified=False,quality_qualified=False,retention=retained,
        compiler_artifacts={str(path):dict(bytes=path.stat().st_size,sha256=sha(path)) for path in artifacts},
        closure_source_sha256=sha(Path(__file__)),
        scope='Terminal CPU source pins, hidden-device container policy, all four target bindings, '
              'BF16/FP32 MMA, shared storage and complete compiler artifacts independently checked '
              'and retained. A fit result alone admits no GPU, numerical, performance or model trial. '
              'No serving, useful MFU, power/bandwidth or task-quality qualification.')
    with (HERE/'closed_compile.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('passed','source_pins_verified','all_shared_fits','retention')}))
