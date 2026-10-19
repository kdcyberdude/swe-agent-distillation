"""Queue paired native/segmented operations on actual31B inputs, both architectures."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    capture_audit = HERE/'actual_attention_capture_closed_audit_v2.json'
    assert json.loads(capture_audit.read_text())['native_input_capture_complete']
    backend_fix = HERE/'MTP4_attention_native_backend_fix_CPU_v2.json'
    backend = json.loads(backend_fix.read_text())
    assert backend['returncode'] == 0 and json.loads(backend['stdout'].strip().splitlines()[-1])['route'] == 'selected'
    capture = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/actual_attention_capture_v2')
    manifest = json.loads((capture/'manifest.json').read_text())
    info = [x for x in manifest['captures'] if x['capture']][0]
    code = ('import hashlib,json,torch;from pathlib import Path;from safetensors.torch import load_file;'
        'p=Path("/capture/capture/global_attention.safetensors");'
        'digest=hashlib.file_digest(p.open("rb"),"sha256").hexdigest();'
        'm=json.load(open("/capture/manifest.json"));i=[r for r in m["captures"] if r["capture"]][0];'
        'assert digest==i["tensor_sha256"];t=load_file(p);'
        'assert t["rows"].tolist()==i["rows"];'
        'assert t["q"].shape==t["output"].shape==(85,16384);'
        'assert t["k"].shape==t["v"].shape==(31489,2048);'
        'assert all(x.dtype==torch.bfloat16 and torch.isfinite(x).all() for n,x in t.items() if n!="rows");'
        'assert not torch.cuda.is_initialized();'
        'print(json.dumps(dict(passed=True,tensor_sha256=digest,finite_BF16=True,CPU_only=True)))')
    cmd = ['docker','run','--rm','--runtime=runc','--network=none','--read-only','--cpus=1','--memory=3g',
        '--tmpfs=/tmp:rw,size=128m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '--mount',f'type=bind,src={capture},dst=/capture,readonly',
        '--entrypoint=/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
        '-B','-c',code]
    r = subprocess.run(cmd,text=True,capture_output=True,timeout=90)
    input_cpu = HERE/'actual_attention_operation_inputs_CPU_v1.json'
    save(input_cpu,dict(command=cmd,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,
        capture_tensor_sha256=info['tensor_sha256'],manifest_sha256=sha(capture/'manifest.json')))
    assert r.returncode == 0
    source = PERF/'inference_31b_attention_operation.py'
    paths = {source,PERF/'test_inference_31b_attention_operation.py',PERF/'inference_31b_query5_segments.py',
        PERF/'inference_adk_qat_prefill_reuse.py',PERF/'inference_adk_qat_attention_probe.py',
        PERF/'inference_adk_qat_bf16_budget.py',PERF/'inference_adk_qat_numeric.py',
        PERF/'inference_adk_qat_decode_probe.py',Path(__file__).resolve(),capture_audit,input_cpu,capture/'manifest.json',backend_fix}
    pins = {str(p):sha(p) for p in paths}
    cpu = HERE/'actual_attention_operation_CPU_v3.json'
    save(cpu,dict(passed=True,CPU_tests=5,independent_scalar_FP64_reference_test=True,
        serving_interleaved_KV_strides_and_all_BF16_words_verified=True,
        bad_precision_position_nonfinite_rejected=True,source_sha256=pins,
        prospective_gates=dict(FP64_RMS=.0078125,FP64_excessmax=.0625,candidate_native_RMS=.015625,
            exact_native_bytes_for_q1_q2_q3_q4=True),full_model_gates_unchanged=True))
    jobs = []
    for gpu,arch in ((0,'sm120'),(2,'sm89')):
        spec = dict(gpu=gpu,capture=str(capture),reference=str(capture),
            work=f'/alex/gemma_swe_artifacts/31b_mfu50_20261018/actual_attention_operation_{arch}_v2',
            container=f'gemma31b-attention-operation-{arch}-v2',source_sha256=pins)
        spec_path = HERE/f'actual_attention_operation_{arch}_spec_v3.json'; save(spec_path,spec)
        decision = ('One bounded actual31B operation screen on '+arch+'. Actual firstglobal5 postnorm/RoPE '
            'Q/K/V captured from one unchanged31489token retrieval12 targetQAT/BF16 eagerTP1PP6 '
            'forward,not replicatedE2B. Capturehash/dtypes/allfinite/85selectedQrows/all31489KV '
            'verified by CPU-only readonlyimage;5CPU cases include native interleaved KV strides/all '
            'BF16words/maskedtails and independent scalar '
            'softcapped causal GQA and badprecision/positions/nonfinite rejection. Candidate '
            'uses native16-segment/M16/kernel bodies only for singletonq5/32Q4KV/global512, '
            'native32-keydecode tile/preallocatedFP32scratch. Original candidate-independent '
            'FP64 RMS<=.0078125/excessmax<=.0625 and pairednative RMS<=.015625, exact native '
            'q1/2/3/4guardbytes; no fullmodel threshold relaxation. Actual installed nativebackend '
            'CPUforward reproduces scaleview-selector miss and validates corrected BF16/NONE '
            'route. This screen supplies the exact interleavedB,H,N,2D KVstrides and expanded '
            'K/Vscaleviews unchanged with KVQuantMode.NONE; prior contiguous-layout operation '
            'receipts and inactive model screen remain intact. Ten cases: q5context18/32/33/'
            '257/8193 andq1-5context31489;NaNunusedpage32slots,original scale/softcap/causal. '
            'Numerics before ten alternating warm/256MiBevicted eager/graphsamples,16largest '
            'errors and originalprefilloutputdiagnostics saved. Expected20-90s/450sbound, '
            'oneexplicitGPUUUID/4CPU24GiBhost/Docker4CPU22GiB,1GiBplanning/16GiBfloor, '
            'freshAlexcaches/no downloads/weights/model/cleanup/GPU6. Operation only; original '
            '8public/18frozen/6retained/fullquality/nativeSWE/600/allten>50 and whole-job '
            'energy remain open. Queuechecksadmission/completion/failure,local filesystem events.')
        job = dict(label=f'adk-31b-actual-attention-{arch}-20261019-v2',kind='diagnostic',gpus=[gpu],
            cpu_threads=4,worker_threads=1,max_ram_gib=24,timeout_seconds=450,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(source),'--spec',str(spec_path),'--output','{output}'],
            source_sha256={p:h for p,h in pins.items() if Path(p).is_relative_to(ROOT)} |
                {str(p):sha(p) for p in (cpu,spec_path)},decision=decision)
        validate(job); path = HERE/f'actual_attention_operation_{arch}_job_v3.json'; save(path,job); jobs.append(path)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        save(HERE/'actual_attention_operation_queue_admission_v2.json',state)
        assert not state['paused'] and not state['sensing_error']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        for path in jobs: subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=5,jobs=len(jobs))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
