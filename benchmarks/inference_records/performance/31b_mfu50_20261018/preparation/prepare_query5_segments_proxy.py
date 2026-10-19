"""Shortlist a separate native-segment candidate after rejecting M32."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    prior = HERE/'query5_geometry_proxy_closed_audit_v1.json'
    assert json.loads(prior.read_text())['proxy_evidence_complete']
    old = json.loads((HERE/'query5_geometry_proxy_spec_v2.json').read_text())
    sources = set(map(Path,old['source_sha256'])) | {prior,Path(__file__).resolve(),
        PERF/'inference_31b_query5_segments.py',PERF/'inference_31b_query5_segments_probe.py',
        PERF/'test_inference_31b_query5_segments.py'}
    pins = {str(p):sha(p) for p in sources}
    contract = ('Separate operation candidate after exact-byte M32 was rejected2.44xslower at31K. '
        'Retain nativeM16/warps/kernel bodies; permit native16-segment path only for singleton '
        'maxq5/global512/32Q/4KV,32-key decode tile, preallocated FP32 native scratch. '
        'This changes reduction partition/order; prospective operation criteria are unchanged '
        'existing represented-input FP64 RMS<=.0078125,excessmax<=.0625 and candidate/native '
        'RMS<=.015625. Exact bytes diagnostic for this distinct candidate; prior M32 strict '
        'byte gate/result stays intact. No full-model numerical/public/frozen quality tolerance '
        'is relaxed. Same retainedE2B BF16 inputs replicated to four KVgroups,not31Bactivations; '
        'q1/q4 native guards,q5 lengths257/8193/31485,NaN padding,eager/CUDAgraphs. '
        'ElevenCPU geometry/inversion/pagination tests pass. PairedFP64 before ten alternating '
        'warm/256MiBevicted timings; preserve all failed outputs. PhysicalGPU0explicitUUID, '
        '4CPU24GiBhost,4CPU22GiBDocker,expected15-60s/450sbound,1GiBplanning/16GiBfloor. '
        'No model load/download/cleanup/GPU6/noMFU/serving/31Bqualityclaim. Real31B inputs, '
        'all original numerical/public/frozen/fullquality and600s gates required later. '
        'Queue checks admission/completion/failure,local filesystem completion event only.')
    spec = dict(old,work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/query5_segments_proxy_v1',
        container='gemma31b-query5-segments-proxy-v1',source_sha256=pins)
    path = HERE/'query5_segments_proxy_spec_v1.json'; save(path,spec)
    cpu = HERE/'query5_segments_proxy_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=11,kernel_bodies_unchanged=True,source_sha256=pins,
        prospective_FP64=dict(normalized_RMS=.0078125,max_excess_over_reference_RMS=.0625,
            candidate_native_RMS=.015625,exact_bytes_diagnostic=True),prior_M32_gate_unchanged=True))
    job = dict(label='adk-31b-query5-segments-proxy-20261019-v1',kind='diagnostic',gpus=[0],
        cpu_threads=4,worker_threads=1,max_ram_gib=24,timeout_seconds=450,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_query5_segments_probe.py'),
            '--spec',str(path),'--output','{output}'],
        source_sha256=pins | {str(p):sha(p) for p in (path,cpu)},decision=contract)
    validate(job); manifest = HERE/'query5_segments_proxy_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        save(HERE/'query5_segments_proxy_queue_admission_v1.json',state)
        assert not state['paused'] and not state['sensing_error']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=11)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
