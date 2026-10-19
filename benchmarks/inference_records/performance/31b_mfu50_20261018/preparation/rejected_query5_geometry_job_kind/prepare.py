"""Admit a bounded operation shortlist, never a31B quality result."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    old = json.loads((ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/query5_range_v346/sm120_spec.json').read_text())
    capture,reference = Path(old['capture']),Path(old['reference'])
    control = json.loads((reference/'audit.json').read_text())
    assert control['passed'] and sha(capture/'manifest.json') == control['original_capture_manifest_sha256']
    # The original capture is root-owned; read it without changing its modes.
    command = ['docker','run','--rm','--runtime=runc','--network=none','--read-only',
        '--cpus=1','--memory=64m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '--mount',f'type=bind,src={capture},dst=/capture,readonly','--entrypoint=/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
        '-c','import hashlib;from pathlib import Path;print(hashlib.file_digest(Path("/capture/projection_inputs.safetensors").open("rb"),"sha256").hexdigest())']
    digest = subprocess.check_output(command,text=True,timeout=60).strip()
    assert digest == control['original_capture_tensor_sha256']
    save(HERE/'query5_geometry_proxy_readonly_input_CPU_v1.json',dict(passed=True,command=command,
        tensor_sha256=digest,metadata_and_permissions_unchanged=True,GPU_devices=0))
    names = ('inference_31b_query5_geometry_probe.py','test_inference_31b_query5_geometry_probe.py',
        'inference_adk_qat_query5_tile.py','inference_adk_qat_prefill_reuse.py',
        'test_inference_adk_qat_query5_tile.py','inference_adk_qat_attention_probe.py',
        'inference_adk_qat_attention_numeric.py','inference_adk_qat_bf16_budget.py',
        'inference_adk_qat_decode_probe.py','inference_adk_qat_numeric.py')
    sources = {PERF/name for name in names} | {Path(__file__).resolve(),
        HERE/'MTP4_attention_geometry_CPU_v1.json',HERE/'MTP4_query5_parallel_reference_research_CPU_v1.json'}
    runtime = {str(p):sha(p) for p in sources}
    decision = ('One bounded SM120 singleton32Q/4KV/global512/page32 MTPq5 tile shortlist. Closed31B '
        'trace global attention~1.1ms/layer,255registers/thread warrants testing native M16 vsM32/fourwarps. '
        'Input is retainedE2B BF16 postnorm/RoPE Q/K/V with four identical KVgroups, explicitly not31B '
        'activations. Native q1/q4 guards and q5 at257/8193/31485 positions, same represented CPUFP64 '
        'before timing; fixed RMS<=.0078125/excessmax<=.0625 and exact candidate/native output bytes. '
        'Keep existing kernel bodies/precision/masks/softcap. Fourteen CPU pagination/AST/source/guard '
        'checks passed. Ten alternating eager/graph warm/256MiBevicted samples, no model load, serving '
        'change, fullquality, MFU or speedup claim. Cost expected30-120s/450sbound, physicalGPU0explicitUUID '
        'only,4CPU24GiBhost,originalDocker4CPU22GiB, noGPU6. Proxy chooses whether actual31B capture '
        'is worth its cost; actual31B operation/numerical/fullquality/sustained gates remain open. '
        'No downloads/copies/cleanup; outputs/cache onAlex,1GiBplanning/16GiBfreefloor. '
        'Queue checks admission/completion/failure; local completion filesystem event only.')
    spec = dict(gpu=0,capture=str(capture),reference=str(reference),
        work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/query5_geometry_proxy_v1',
        container='gemma31b-query5-geometry-proxy-v1',source_sha256=runtime)
    path = HERE/'query5_geometry_proxy_spec_v1.json'
    save(path,spec)
    cpu = HERE/'query5_geometry_proxy_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=14,GPU_initialized=False,source_sha256=runtime,
        scope='Pagination/group identity/NaN padding and unchanged native AST/source/selection guards. No31B activation or operation qualification.'))
    job = dict(label='adk-31b-query5-geometry-proxy-20261019-v1',kind='performance',gpus=[0],
        cpu_threads=4,worker_threads=1,max_ram_gib=24,timeout_seconds=450,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_query5_geometry_probe.py'),
            '--spec',str(path),'--output','{output}'],
        source_sha256=runtime | {str(p):sha(p) for p in (path,cpu)},decision=decision)
    validate(job)
    manifest = HERE/'query5_geometry_proxy_job_v1.json'
    save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        save(HERE/'query5_geometry_proxy_queue_admission_v1.json',state)
        assert not state['paused'] and not state['sensing_error']
        import shutil
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(runtime),CPU_tests=14)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
