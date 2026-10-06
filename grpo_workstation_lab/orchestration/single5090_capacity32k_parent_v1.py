"""Root-only one-5090 numeric32k capacity probe; default CPU dry path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import resume_acting_actor_parent_v2 as previous
import single5090_capacity_numeric_v1 as numeric

parent, ownership = previous.parent, previous.ownership
IDENT, UNIT, OUT = numeric.OUT.name, numeric.UNIT, numeric.OUT
TMP = Path(f'/tmp/sgc32kv1-u{os.getuid()}')
SITE = LAB / 'adapters/single5090_capacity_site_v1'
PACKET = LAB / 'reports/single5090_capacity32k_v1_CPU_candidate.json'
sha, load = previous.sha, previous.load


def actor_argv():
    return [str(ROOT / 'benchmarks/.venv/bin/vllm'), 'serve', str(previous.MODEL),
        '--served-model-name', previous.MODEL.name, '--host', '127.0.0.1', '--port', '8037',
        '--pipeline-parallel-size', '1', '--tensor-parallel-size', '1', '--max-model-len', '32768',
        '--max-num-seqs', '1', '--max-num-batched-tokens', '1024', '--block-size', '16',
        '--kv-cache-memory-bytes', '4831838208', '--language-model-only', '--enable-prefix-caching',
        '--enable-lora', '--max-lora-rank', '32', '--lora-dtype', 'bfloat16',
        '--logprobs-mode', 'raw_logprobs', '--no-async-scheduling',
        '--compilation-config', '{"inductor_compile_config":{"emulate_precision_casts":true}}',
        '--kernel-config', '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}']


def build():
    previous.model_identity()
    paths = (Path(__file__), Path(numeric.__file__), SITE / 'sitecustomize.py', Path(previous.__file__),
        Path(parent.__file__), Path(ownership.__file__), Path(parent.parent.__file__), Path(parent.lease.__file__),
        LAB / 'inventory/hardware.json', previous.MODEL_RECEIPT, previous.MODEL / 'config.json',
        LAB / 'reports/single5090_actor32k_capacity_CPU_bound_v1.json',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/kv_cache_utils.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py',
        LAB / 'tests/test_single5090_capacity32k_v1.py')
    request = parent.request(OUT, [1], 8037, ram=64, cpu=8, timeout=900)
    request.update(per_gpu_peak_vram_gib_estimate=27.85,
        per_gpu_peak_vram_gib_estimate_by_index=[27.85], per_gpu_reserve_gib=2)
    return {'schema_version': 1, 'id': IDENT, 'unit': UNIT,
        'command': ['/usr/bin/env', '--chdir=' + str(ROOT), '/usr/bin/python3', str(Path(__file__)),
            '--worker', '--manifest', str(OUT / 'manifest.json')],
        'actor_argv': actor_argv(), 'resource_request': request,
        'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in paths},
        'root_authorized_once': True, 'policy_density_qualified': False, 'optimizer_admission': False,
        'scope': 'One numeric capacity-only synthetic32760P+8T; no policy/current join or training claim'}


def environment(cache):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GRPO_LAB_', 'VLLM_'))}
    for key in ('PYTHONPATH', 'PYTHONHOME', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
        'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'VLLM_API_KEY'):
        env.pop(key, None)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', TMPDIR=str(TMP), VLLM_RPC_BASE_PATH=str(TMP),
        VLLM_CACHE_ROOT=str(cache / 'vllm'), TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
        CUDA_CACHE_PATH=str(cache / 'cuda'), PYTHONPATH=str(SITE) + ':' + str(LAB / 'adapters'),
        PYTHONDONTWRITEBYTECODE='1', VLLM_USE_V2_MODEL_RUNNER='1', GRPO_SINGLE5090_CAPACITY='1')
    return env


def worker(path):
    assert path.resolve() == OUT / 'manifest.json'
    manifest = load(path)
    assert manifest['id'] == IDENT and manifest['unit'] == UNIT and manifest['actor_argv'] == actor_argv()
    assert os.environ.get('INVOCATION_ID') and UNIT in Path('/proc/self/cgroup').read_text()
    for relative, digest in manifest['source_sha256'].items(): assert sha(ROOT / relative) == digest
    previous.model_identity()
    assert not TMP.exists() and not TMP.is_symlink()
    TMP.mkdir(mode=0o700); info = TMP.stat()
    ownership.create(TMP / 'root_owned_capacity_v1.json', {'id': IDENT, 'unit': UNIT,
        'invocation_id': os.environ['INVOCATION_ID'], 'uid': os.getuid(), 'device': info.st_dev, 'inode': info.st_ino})
    cache = OUT / 'cache'; cache.mkdir(mode=0o700)
    ownership.create(OUT / 'server_config.json', {'argv': actor_argv(), 'physical_gpu_indices': [1],
        'pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'], 'policy_density_qualified': False,
        'loaded_adapter_state': 'none_requested', 'capacity_only': True})
    os.chdir(ROOT)
    os.execvpe(manifest['actor_argv'][0], manifest['actor_argv'], environment(cache))


def capacity_request():
    manifest = load(OUT / 'manifest.json'); owner = load(OUT / 'parent_owned_v1.json')
    for relative, digest in manifest['source_sha256'].items(): assert sha(ROOT / relative) == digest
    def owned():
        current = ownership.identity(ownership.Ops(), UNIT, owner['allowed_cmdlines'], invocation=owner['invocation_id'])
        assert all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
    owned(); previous.model_identity()
    body = numeric.request_body(); ownership.create(OUT / 'capacity_request.json', body)
    request = urllib.request.Request('http://127.0.0.1:8037/v1/completions',
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=300) as response:
        assert response.status == 200
        raw = response.read(4 * 1024**2 + 1); assert len(raw) <= 4 * 1024**2
    ownership.create(OUT / 'capacity_response.json', json.loads(raw))
    result = numeric.verify_response(json.loads(raw), body)
    owned(); previous.model_identity()
    paths = list(OUT.glob('numeric-memory-*.jsonl')); assert len(paths) == 1
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert rows and any(r['phase'] == 'execute_model' for r in rows)
    resident = next(r for r in rows if r['phase'] == 'load_model')
    pid = resident['resident_pid']; uuid = manifest['resource_request']['gpu_uuids'][0]
    assert all(r['resident_pid'] == pid and r['invocation_id'] == owner['invocation_id']
        and r['physical_gpu_index'] == 1 and r['visible_cuda_device'] == 0
        and r['conservative_free_at_peak_reserved_bytes'] >= 2 * 2**30 for r in rows)
    assert owner['control_group'] in Path(f'/proc/{pid}/cgroup').read_text()
    gpu_csv = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True, timeout=8)
    mapped = [line.split(',') for line in gpu_csv.splitlines() if line.split(',')[0].strip() == uuid]
    assert len(mapped) == 1 and int(mapped[0][1]) == pid
    result.update(status='actual_single5090_numeric32768_capacity_pass', elapsed_seconds=time.monotonic()-started,
        actor_owner=owner, resident=resident, numeric_observation_count=len(rows),
        max_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
        max_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
        min_peak_free_bound_bytes=min(r['conservative_free_at_peak_reserved_bytes'] for r in rows),
        actual_GPU_compute_mapping_csv=','.join(mapped[0]), numeric_memory_sha256=sha(paths[0]),
        manifest_sha256=sha(OUT / 'manifest.json'), policy_density_qualified=False,
        optimizer_admission=False, scope=manifest['scope'])
    ownership.create(OUT / 'capacity_result.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'elapsed_seconds', 'input_tokens', 'output_tokens',
        'max_allocated_bytes', 'max_reserved_bytes', 'min_peak_free_bound_bytes')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--worker', action='store_true'); parser.add_argument('--manifest', type=Path)
    parser.add_argument('--capacity-request', action='store_true')
    args = parser.parse_args()
    if args.worker:
        assert not args.execute and not args.capacity_request and args.manifest
        worker(args.manifest); return
    if args.capacity_request:
        assert not args.execute and not args.manifest and args.packet_sha == sha(PACKET)
        capacity_request(); return
    manifest = build()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'actor_argv': manifest['actor_argv'],
            'resource_request': manifest['resource_request'], 'GPU_actions': 0, 'HTTP_requests': 0})); return
    assert args.packet_sha == sha(PACKET)
    packet = load(PACKET); assert packet['CPU_checks_passed'] == 5 and packet['CUDA_initialized'] is False
    parent.parent.verify_pins(packet['source_sha256'])
    manifest['source_sha256'][str(PACKET.relative_to(ROOT))] = sha(PACKET)
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
        [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__': main()
