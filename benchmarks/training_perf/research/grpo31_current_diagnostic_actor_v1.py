"""Build/execute an admitted serving worker or request; never launch a service."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

import grpo31_current_diagnostic_v1 as d

SITE = Path(__file__).with_name('grpo31_current_diagnostic_site_v1')


def private_tmp(identity):
    return Path('/tmp/grpo31diag-' + d.hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))


def source_pins():
    seeds = [Path(__file__), Path(d.__file__), SITE / 'sitecustomize.py',
        d.ADAPTERS / 'single5090_native_policy_site_v1/sitecustomize.py',
        d.ADAPTERS / 'resume_frozen_compactor_activation_site_v1/sitecustomize.py',
        d.ADAPTERS / 'single5090_capacity_numeric_v3.py',
        d.LAB / 'orchestration/single5090_native_policy_actor_parent_v1.py',
        d.LAB / 'orchestration/resume_acting_actor_parent_v2.py']
    seen, pending = set(), list(seeds)
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        seen.add(path)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                for base in (d.ADAPTERS, d.LAB / 'orchestration', Path(__file__).parent):
                    candidate = base / (name.replace('.', '/') + '.py')
                    if candidate.is_file(): pending.append(candidate)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith('.py'):
                for base in (path.parent, d.ADAPTERS, d.ROOT):
                    candidate = base / node.value
                    if candidate.is_file() and candidate.resolve().is_relative_to(d.ROOT): pending.append(candidate)
        d.require(len(seen) < 1000, 'Bounded local source graph')
    # Exact overlay pins and the existing raw sampler are part of the runtime contract.
    overlay = ast.parse((d.ADAPTERS / 'vllm30_v2_activation_v5.py').read_text())
    for node in overlay.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'PINNED':
            for relative, original, staged in ast.literal_eval(node.value).values():
                for path, digest in ((d.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages' / relative, original),
                                     (d.ADAPTERS / 'vllm30_v2_capture_staged_v5' / relative, staged)):
                    d.require(d.sha(path) == digest, 'Original overlay source changed')
                    seen.add(path)
    seen.add(d.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py')
    seen.update(d.MODEL / name for name in ('config.json', 'tokenizer_config.json', 'chat_template.jinja'))
    seen.add(d.LAB / 'inventory/hardware.json')
    return {str(path.relative_to(d.ROOT)): d.sha(path) for path in sorted(seen)}


def build(role, identity, port, authorized=False):
    packet = d.read(d.PLAN)
    prefix = 'RESUMHEADPP1' if role == 'actor' else 'RESUMFROZEN'
    d.require(identity.startswith(prefix) and identity.isalnum() and identity.isupper(), 'Fresh explicit namespace')
    out = d.LAB / 'experiments' / identity
    d.require(not out.exists(), 'Create-only service artifact')
    indices = [0] if role == 'actor' else [2, 3, 4]
    inventory = d.read(d.LAB / 'inventory/hardware.json')['gpus']
    pins = source_pins()
    model = d.model_witness(d.MODEL / 'model.safetensors', packet['retained_full_hash_receipt']['path'])
    pins[str(Path(model['retained_receipt_path']).relative_to(d.ROOT))] = model['retained_receipt_sha256']
    return dict(schema_version=2, diagnostic_schema=d.SCHEMA, diagnostic_role=role, id=identity,
        unit='grpo-lab-' + identity.lower() + '.service', root_authorized_once=authorized,
        actor_manifest_kind=d.ACTOR_KIND if role == 'actor' else 'resum_frozen_compactor_actor_v1',
        GPU_input_layout='none', policy_version='base', optimizer_admission=False,
        policy_density_qualified=False, strict_native_density_qualified=False,
        frozen_policy=role == 'compactor', current_head_capture_enabled=role == 'actor',
        current_diagnostic_packet=dict(path=str(d.PLAN), sha256=d.sha(d.PLAN)),
        private_TMP=str(private_tmp(identity)),
        model_witness=model, source_sha256=pins, actor_argv=d.recipe(role, identity, port),
        command=['/usr/bin/env', '--chdir=' + str(d.ROOT), str(d.ROOT / 'benchmarks/.venv/bin/python'),
            str(Path(__file__).resolve()), '--worker', '--manifest', str(out / 'manifest.json')],
        resource_request=dict(artifact_root=str(out), physical_gpu_indices=indices,
            gpu_uuids=[inventory[i]['uuid'] for i in indices], ports=[port],
            per_gpu_peak_vram_gib_estimate=27.85 if role == 'actor' else 21.0,
            per_gpu_reserve_gib=2, cpu_threads=8, host_ram_peak_gib_estimate=64,
            host_ram_reserve_gib=0, docker_slots=0, disk_free_min_gib=50, disk_output_quota_gib=16,
            timeout_seconds=4500 if role == 'actor' else 900, timeout_stop_seconds=90),
        current_head_capture=dict(enabled=True, density_basis='shared_native_backbone_independent_current_head',
            policy_version='base', policy_alias=d.MODEL.name,
            policy_checkpoint='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2',
            base_checkpoint_sha256=d.BASE_SHA, single_update_only=True, combined_token_ceiling=32768),
        native_policy_geometry=packet['PP1_geometry'], scope=packet['scope'])


def worker(path):
    m = d.preflight(path, runtime=True)
    out = Path(path).parent
    tmp = private_tmp(m['id'])
    d.require(str(tmp) == m['private_TMP'], 'Exact private TMP namespace')
    d.require(not tmp.exists() and not tmp.is_symlink(), 'Create-only private TMP')
    tmp.mkdir(mode=0o700)
    info = tmp.stat()
    d.write(out / 'private_TMP_identity.json', dict(path=str(tmp), id=m['id'], unit=m['unit'],
        invocation_id=os.environ['INVOCATION_ID'], uid=os.getuid(), device=info.st_dev, inode=info.st_ino))
    d.write(out / 'current_model_stat_header_witness.json', m['model_witness'])
    for name in ('imports', 'capture', 'resident', 'cache'):
        (out / name).mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GRPO_LAB_', 'VLLM_', 'GRPO31_'))}
    for key in ('PYTHONPATH', 'PYTHONHOME', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
                'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'VLLM_API_KEY', 'CUDA_VISIBLE_DEVICES'):
        env.pop(key, None)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(map(str, m['resource_request']['physical_gpu_indices'])),
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TMPDIR=str(tmp), VLLM_RPC_BASE_PATH=str(tmp),
        VLLM_CACHE_ROOT=str(out / 'cache/vllm'), TORCHINDUCTOR_CACHE_DIR=str(out / 'cache/inductor'),
        CUDA_CACHE_PATH=str(out / 'cache/cuda'), PYTHONPATH=':'.join(map(str, (SITE, Path(__file__).parent, d.ADAPTERS))),
        PYTHONDONTWRITEBYTECODE='1', VLLM_USE_V2_MODEL_RUNNER='1', GRPO_LAB_V2_RESIDENT_ENABLE='1',
        GRPO31_CURRENT_DIAGNOSTIC_MANIFEST=str(Path(path).resolve()), GRPO_LAB_CURRENT_HEAD_MANIFEST=str(Path(path).resolve()),
        GRPO_LAB_FROZEN_COMPACTOR_MANIFEST=str(Path(path).resolve()), GRPO_LAB_CAPTURE_DIR=str(out / 'capture'),
        GRPO_LAB_V2_IMPORT_DIR=str(out / 'imports'), GRPO_LAB_V2_RESIDENT_DIR=str(out / 'resident'))
    d.write(out / 'server_config.json', dict(argv=m['actor_argv'], physical_gpu_indices=m['resource_request']['physical_gpu_indices'],
        max_model_len=32768, adapter_state='none_loaded', pid=os.getpid(), invocation_id=os.environ['INVOCATION_ID'],
        diagnostic_schema=d.SCHEMA, strict_native_density_qualified=False, native_policy_geometry=m['native_policy_geometry'], scope=m['scope']))
    os.chdir(d.ROOT)
    os.execvpe(m['actor_argv'][0], m['actor_argv'], env)


def owned(path):
    sys.path[:0] = [str(d.LAB / 'orchestration'), str(d.ADAPTERS)]
    import qatservicev90_eval_parent_support_v1 as support
    m = d.preflight(path)
    owner = d.read(Path(path).parent / 'parent_owned_v1.json')
    current = support.identity(support.Ops(), m['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    d.require(all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group')), 'Owned service changed')
    return owner


def request(path, output, body_path=None, capacity=False):
    import subprocess
    m = d.preflight(path)
    owner = owned(path)
    out = Path(output)
    d.require(out.is_relative_to(Path(path).parent) and not out.exists(), 'Create-only child request evidence')
    out.mkdir(mode=0o700)
    if capacity:
        d.require(m['diagnostic_role'] == 'actor' and body_path is None, 'Capacity only on the actual PP1 actor')
        sys.path.insert(0, str(d.ADAPTERS))
        import single5090_capacity_numeric_v3 as numeric
        body = numeric.request_body()
    else:
        body = d.read(body_path)
        d.require(body['model'] == d.MODEL.name and body.get('n', 1) == 1
            and type(body['max_tokens']) is int and 0 < body['max_tokens'] <= (128 if m['diagnostic_role'] == 'actor' else 2048)
            and body.get('stream', False) is False and body.get('ignore_eos', False) is False,
            'Bounded actual request, no forced capacity controls')
        if m['diagnostic_role'] == 'compactor':
            d.require(body.get('chat_template_kwargs', {}).get('enable_thinking') is False, 'Original frozen summary route')
    d.write(out / 'request.json', body)
    endpoint = '/v1/completions' if 'prompt' in body else '/v1/chat/completions'
    call = urllib.request.Request('http://127.0.0.1:' + str(m['resource_request']['ports'][0]) + endpoint,
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    began = time.monotonic()
    with urllib.request.urlopen(call, timeout=3000 if capacity else 180) as response:
        d.require(response.status == 200, 'Actual HTTP200 required')
        raw = response.read(4 * 1024**2 + 1)
        d.require(len(raw) <= 4 * 1024**2, 'Bounded raw response')
        headers = dict(response.headers)
    value = json.loads(raw)
    d.write(out / 'response.json', value)
    d.require(owned(path) == owner, 'Request service epoch changed')
    transport = dict(endpoint=endpoint, body_sha256=d.sha(out / 'request.json'), response_sha256=d.sha(out / 'response.json'),
        headers=headers, status=200, owner=owner, manifest_sha256=d.sha(path), elapsed_seconds=time.monotonic()-began,
        behavior_density_admitted=False, optimizer_admission=False)
    d.write(out / 'transport.json', transport)
    if not capacity:
        return transport
    verified = numeric.verify_response(value, body)
    memory_files = list(Path(path).parent.glob('numeric-memory-*.jsonl'))
    d.require(len(memory_files) == 1, 'One actual numeric worker')
    rows = [json.loads(line) for line in memory_files[0].read_text().splitlines()]
    resident = next(row for row in rows if row['phase'] == 'load_model')
    d.require(rows and any(row['phase'] == 'execute_model' for row in rows)
        and all(row['resident_pid'] == resident['resident_pid'] and row['invocation_id'] == owner['invocation_id']
            and row['physical_gpu_index'] == 0 and row['visible_cuda_device'] == 0
            and row['conservative_free_at_peak_reserved_bytes'] >= 2 * 2**30 for row in rows)
        and (resident['text_start_layer'], resident['text_end_layer'], resident['layer_count']) == (0, 60, 60),
        'All60 one-device balanced allocator reserve')
    mapping = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True, timeout=8)
    selected = [line.split(',') for line in mapping.splitlines() if line.split(',')[0].strip() == m['resource_request']['gpu_uuids'][0]]
    d.require(len(selected) == 1 and int(selected[0][1]) == resident['resident_pid']
        and owner['control_group'] in Path(f"/proc/{resident['resident_pid']}/cgroup").read_text(), 'Actual GPU0 worker/UUID/cgroup')
    # Freeze just the observations for this request; the live observer may append later.
    snapshot = out / 'numeric-memory-snapshot.json'
    d.write(snapshot, rows)
    evidence = {str(p): d.sha(p) for p in (out / 'request.json', out / 'response.json', out / 'transport.json', snapshot)}
    result = dict(verified, **transport)
    result.update(schema='grpo31_current_balanced_capacity_result_v1', status='actual_current31b_balanced_capacity_pass',
        boot_id=m['model_witness']['current_boot_id'], resident=resident,
        min_peak_free_bound_bytes=min(row['conservative_free_at_peak_reserved_bytes'] for row in rows),
        policy_density_qualified=False, evidence_sha256=evidence, actual_GPU_mapping=selected[0],
        forced_ignore_eos=True, scope='Synthetic balanced capacity only; no task reward/density/training proof')
    d.write(out / 'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--build', choices=('actor', 'compactor'))
    parser.add_argument('--id'); parser.add_argument('--port', type=int)
    parser.add_argument('--capacity-request', action='store_true')
    parser.add_argument('--request-body', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.build:
        d.require(not args.worker and not args.manifest and not args.capacity_request and not args.request_body,
                  'Build is source-only, not execution')
        d.write(args.output, build(args.build, args.id, args.port))
    elif args.worker:
        d.require(args.manifest and not args.capacity_request and not args.request_body, 'Only worker')
        worker(args.manifest.resolve())
    else:
        d.require(args.manifest and args.output and (args.capacity_request != bool(args.request_body)), 'One explicit request')
        request(args.manifest.resolve(), args.output.resolve(), args.request_body, args.capacity_request)
