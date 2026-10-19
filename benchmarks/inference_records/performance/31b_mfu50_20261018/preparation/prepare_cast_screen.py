"""Freeze actual native fusion arithmetic tests, then optionally enqueue them."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from gpu_queue import UUIDS, validate
import inference_31b_cast_screen as controller


def prepare(admit):
    old = json.loads((HERE/'norm_determinism_sm120_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_screen_prepared_v3')
    prepared.mkdir(exist_ok=True); bundle = prepared/'bundle'; bundle.mkdir(exist_ok=True)
    for name in ('inference_31b_cast_screen.py', 'inference_31b_cast_bounds.py', 'inference_31b_norm_determinism.py', 'inference_adk_qat_attention_probe.py'):
        source = PERF/name; target = bundle/name
        if target.exists():
            assert sha(source) == sha(target), 'Preserve pinned source bundle'
        else:
            shutil.copyfile(source, target)
    image = old['image']; image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', image], text=True).strip()
    assert image_id == old['image_id']
    command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '1g', '--tmpfs', '/tmp:rw,size=128m',
               '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '--entrypoint', '/usr/bin/python3', image, '-c',
               'import hashlib,importlib.util,json,pathlib; r=pathlib.Path(importlib.util.find_spec("vllm").origin).parent; print(json.dumps({n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in '+repr(controller.NATIVE_FILES)+'}))']
    native = json.loads(subprocess.check_output(command, text=True))
    contract = dict(prospective=True, operations=list(controller.OPERATIONS), batches=[1, 512, 2048], fixtures=['retained_down_projection_proxy', 'deterministic_scaled_BF16_stress'],
        reference='FP64 algebra on the exact represented BF16 inputs, checkpoint BF16 norm weights/scalar, and BF16 cos/sin coefficients; independent Python math.fsum/tanh first-row/head checks at three columns/output. Ideal reference has no intermediate BF16 stores; errors and eager BF16 differences reported separately.',
        intervals='FP32 endpoints use 2u per add/multiply (u=2^-24) covering RN plus FP64 endpoint arithmetic. Positive squared RMS reduction, mean, eps use gamma(H+4); rsqrt uses8u. Propagate sign-safe products and cancellation through intervals. Each native BF16 operation boundary includes the hull of retained FP32 and monotonic BF16-rounded endpoints; final outputs round endpoints to BF16. GELU tanh polynomial uses gamma16 on its same-sign argument; tanh uses8u absolute around tanh of argument endpoints. This covers preserving or eliding intermediate stores, never arbitrary output differences.',
        CUDA_tanh_source='https://docs.nvidia.com/cuda/archive/13.0.1/cuda-c-programming-guide/index.html#standard-functions',
        CUDA_tanh_accuracy='Table17: tanhf maximum2 ULP relative to correctly rounded RN. Since abs(tanh)<=1,8u absolute conservatively includes real-to-RN and documented error. Actual generated source uses libdevice.tanh; no exp/pow approximation is substituted by this test.',
        norm_range='Generated finite BF16 fixtures have normal FP32 products and bounded FP32 sums, with row scales2^-6..2^6. Weighted norms use actual checkpoint weights. Scalar is represented BF16[1]. GELU gate clamped±12. No overflow/underflow-bound inference outside these fixtures.',
        rope_scope='Local32Q/16KV/D256/rotary256 and full32Q/4KV/D512/rotary128. Full raw K=V input copies only; K remains learned-normalized/rotated and V separately unweighted-normalized. BF16 coefficients at positions0/8191/32767 use a declared frequency fixture; this tests native rotation arithmetic and partial tails, not correctness of proportional-RoPE cache construction.',
        gate='Every output BF16/shape/finite; zero interval violations; exact fixed-geometry repeats; all independent scalar checks within1e-12*max(1,abs(reference)); installed flag before/after, actual generated kernels and all enable_fp_fusion metadata checked. No cold/batch-invariance requirement, no model or MFU qualification.',
        historical_failures='All prior projection gates and answer-level failures remain binding. A pass is necessary operation evidence before a bounded global-policy model trial, not a quality waiver.')
    bound_path = HERE/'cast_screen_numeric_contract_v1.json'; save(bound_path, contract)
    base = dict(image=image, image_id=image_id, bundle=str(bundle), model=old['model'], inputs=old['inputs'], input_sha256=old['input_sha256']['layer15.pt'],
                model_config_sha256=old['model_config_sha256'], native_sha256=native, source_sha256={str(p): sha(p) for p in sorted(bundle.glob('*.py'))})
    cpu_spec = prepared/'CPU_spec.json'; save(cpu_spec, base)
    cpu_receipt = HERE/'cast_screen_installed_CPU_v3.json'
    if not cpu_receipt.exists():
        records = []
        for mode in ('default', 'emulate'):
            output = prepared/('CPU_'+mode)
            command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '2g', '--tmpfs', '/tmp:rw,size=128m']
            for src, dst, readonly in ((bundle, '/code', True), (Path(old['model']), '/model', True), (Path(old['inputs']), '/inputs', True), (prepared, '/work', False)):
                command += ['--mount', f'type=bind,src={src},dst={dst}'+(',readonly' if readonly else '')]
            for key, value in dict(NVIDIA_VISIBLE_DEVICES='void', CUDA_VISIBLE_DEVICES='', PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                                   TORCHINDUCTOR_EMULATE_PRECISION_CASTS=str(int(mode == 'emulate'))).items():
                command += ['-e', key+'='+value]
            command += ['--entrypoint', '/usr/bin/python3', image, '/code/inference_31b_cast_screen.py', '--worker', '--cpu', '--spec', '/work/CPU_spec.json', '--output', '/work/'+output.name, '--mode', mode]
            result = subprocess.run(command, text=True, capture_output=True, timeout=60)
            record = dict(mode=mode, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            records.append(record)
            if result.returncode:
                save(HERE/('cast_screen_installed_CPU_failure_'+mode+'_v3.json'), record)
                raise ValueError('Installed native CPU preflight failed; preserved failure')
        save(cpu_receipt, dict(passed=True, records=records, model_startups=0, GPU_devices=0, CPU_only=True, fullgraph_Dynamo_eager_backend=True))
    manifests = []
    for gpu in (5, 2):
        name = 'sm120' if gpu == 5 else 'sm89'
        spec = base | dict(gpu=gpu, gpu_uuid=UUIDS[gpu], work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_screen_'+name+'_v3', container='gemma31b-casts-'+name+'-v3')
        path = HERE/('cast_screen_'+name+'_spec_v3.json'); save(path, spec)
        sources = [PERF/name for name in ('inference_31b_cast_screen.py', 'inference_31b_cast_bounds.py', 'inference_31b_norm_determinism.py', 'inference_adk_qat_attention_probe.py')]
        sources += [PERF/'test_inference_31b_cast_bounds.py', Path(__file__).resolve(), bound_path, cpu_receipt, path]
        decision = ('Native global precision-cast policy affects GELU/mul, residual/scalar/norm, embedding/norm and packedQKV norm/RoPE; the prior unary RMS screen is insufficient. '
                    'Both default and emulate native policies in fresh private caches,30cases each, original representedBF16 learned weights and derived retained/stress inputs, prospective FP64 intervals/independent scalar checks. '
                    'Forward-only diagnostic, no custom kernels/quantization/weights/model requests. One exactGPU UUID; GPU6excluded. Expected100-240s/card,900s hard bound;2CPU/12GiBhost/Docker2CPU8GiB/12GiBGPUcap. '
                    'Prior6GiBGPU cap stopped the2048-row FP64 reference after two passing default GELU cases/card;12GiB covers roughly24 simultaneous44M-element FP64 temporaries plus compiled BF16 inputs/outputs. Arithmetic/fixtures/intervals unchanged; prior failures retained. '
                    'No shared-performance/MFU/quality claim and no automatic model successor. Cheaper CPU semantic/bound checks passed but cannot test GPU compiler arithmetic. Preserve all failures.')
        job = dict(label='adk-31b-cast-screen-'+name+'-20261018-v3', kind='diagnostic', gpus=[gpu], cpu_threads=2, worker_threads=1, max_ram_gib=12, timeout_seconds=900,
                   command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_31b_cast_screen.py'), '--spec', str(path), '--output', '{output}'],
                   source_sha256={str(p): sha(p) for p in sources}, decision=decision)
        validate(job); manifest = HERE/('cast_screen_'+name+'_job_v3.json'); save(manifest, job); manifests.append(manifest)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        assert not state['paused'] and not state['sensing_error']
        for manifest in manifests:
            subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, jobs=list(map(str, manifests)), installed_CPU_receipt=str(cpu_receipt))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
