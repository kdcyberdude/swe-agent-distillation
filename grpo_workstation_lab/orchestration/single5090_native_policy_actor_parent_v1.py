"""Root-owned PP1 actor; actual capacity and immutable policy proof are required."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import resume_acting_actor_parent_v2 as ordinary
import resume_head_updated_acting_actor_parent_v1 as updated
import single5090_native_policy_geometry_v1 as geometry
import native_current_density_probe_v1 as proof

parent, ownership = ordinary.parent, ordinary.ownership
sha, load, MODEL = ordinary.sha, ordinary.load, ordinary.MODEL
SITE = LAB / 'adapters/single5090_native_policy_site_v1'
PACKET = LAB / 'reports/single5090_native_policy_actor_parent_v1_CPU_candidate.json'
POLICY_PACKET = LAB / 'reports/single5090_native_policy_v1_CPU_candidate.json'
POLICY_PACKET_SHA = '6548b7f201995d995cd7a1e1e7c81a09b9b2cff14076de75aef06d7ffae9cbf3'
BASE_CHECKPOINT = 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'
IDENT = UNIT = OUT = TMP = PORT = GPU = None


def configure_namespace(identity, port, gpu):
    global IDENT, UNIT, OUT, TMP, PORT, GPU
    assert type(identity) is str and re.fullmatch(r'RESUMHEADPP1[A-Z0-9]{1,48}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    assert type(gpu) is int and gpu in (0, 1, 5)
    IDENT, PORT, GPU = identity, port, gpu
    UNIT = 'grpo-lab-' + identity.lower() + '.service'
    OUT = LAB / 'experiments' / identity
    TMP = Path('/tmp/rshpp1-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))


def actor_argv(config):
    assert IDENT is not None
    args = [str(ROOT / 'benchmarks/.venv/bin/vllm'), 'serve', str(MODEL),
        '--served-model-name', MODEL.name, '--host', '127.0.0.1', '--port', str(PORT),
        '--pipeline-parallel-size', '1', '--tensor-parallel-size', '1', '--max-model-len', '32768',
        '--max-num-seqs', '1', '--max-num-batched-tokens', '1024', '--block-size', '16',
        '--kv-cache-memory-bytes', '4831838208', '--enable-prefix-caching',
        '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4',
        '--default-chat-template-kwargs', '{"enable_thinking":true}', '--language-model-only',
        '--enable-lora', '--max-lora-rank', '32', '--lora-dtype', 'bfloat16',
        '--logprobs-mode', 'raw_logprobs', '--no-async-scheduling', '--compilation-config',
        '{"inductor_compile_config":{"emulate_precision_casts":true}}', '--kernel-config',
        '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}']
    if config['policy_version'] != 'base':
        args += ['--lora-modules', config['policy_alias'] + '=' + config['adapter_directory']]
    return args


def policy_config(directory=None, version=None, alias=None, checkpoint=None, pinned_files=None):
    if directory is None:
        assert all(value is None for value in (version, alias, checkpoint, pinned_files)), 'Complete real export or exact base required'
        return {'enabled': True, 'density_basis': updated.adapter.BASIS, 'policy_version': 'base',
            'policy_alias': MODEL.name, 'policy_checkpoint': BASE_CHECKPOINT,
            'base_checkpoint_sha256': updated.adapter.BASE_SHA, 'single_update_only': True,
            'combined_token_ceiling': 32768}
    assert all((version, alias, checkpoint)) and version != 'base'
    config = updated.configure_actual_export(directory, version, alias, checkpoint, pinned_files)
    return copy.deepcopy(config)


def capacity_prerequisite(spec):
    row = geometry.capacity_gate(spec)
    artifact = Path(spec['path']).resolve().parent
    manifest = proof.checked({'path': str(artifact / 'manifest.json'), 'sha256': row['manifest_sha256']})
    owner = load(artifact / 'parent_owned_v1.json')
    hardware = load(LAB / 'inventory/hardware.json')['gpus'][GPU]
    req = manifest['resource_request']
    assert owner == row['actor_owner'] and owner['unit'] == manifest['unit']
    assert row['resident']['invocation_id'] == owner['invocation_id']
    assert req['physical_gpu_indices'] == [GPU] and req['gpu_uuids'] == [hardware['uuid']]
    assert row['resident']['physical_gpu_index'] == GPU and row['resident']['visible_cuda_device'] == 0
    boot_seconds = int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    assert row['resident']['time_ns'] >= boot_seconds * 10**9, 'Actual capacity from this kernel boot required'
    args = manifest['actor_argv']
    for key, value in (('--pipeline-parallel-size', '1'), ('--tensor-parallel-size', '1'),
        ('--max-model-len', '32768'), ('--max-num-seqs', '1'), ('--max-num-batched-tokens', '1024'),
        ('--block-size', '16'), ('--kv-cache-memory-bytes', '4831838208'),
        ('--max-lora-rank', '32'), ('--lora-dtype', 'bfloat16'), ('--logprobs-mode', 'raw_logprobs')):
        assert args[args.index(key) + 1] == value
    assert '--no-async-scheduling' in args and '--enable-lora' in args
    assert args[args.index('--compilation-config') + 1] == '{"inductor_compile_config":{"emulate_precision_casts":true}}'
    assert args[args.index('--kernel-config') + 1] == '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}'
    assert req['per_gpu_reserve_gib'] == 2
    for relative, digest in manifest['source_sha256'].items():
        assert sha(ROOT / relative) == digest
    return row


def host_ram_gate(ram, host_spec, capacity_spec, capacity):
    assert type(ram) is int and ram in (48, 64)
    if ram == 64:
        assert host_spec is None, 'Host highwater proof is only used for the conditional48GiB reservation'
        return None
    assert host_spec is not None, '48GiB requires actual pinned host highwater, not the CPU capacity estimate'
    row = proof.checked(host_spec)
    props = row['actual_properties']
    assert row['kind'] == 'single5090_capacity_actual_host_highwater_v1' and row['root_authorized_once'] is True
    assert row['actual_capacity'] == capacity_spec and row['original_owner'] == capacity['actor_owner']
    assert row['kernel_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    peak = props['MemoryPeak']
    assert type(peak) is int and 0 < peak <= 40 * 2**30, 'Actual peak must leave8GiB within48GiB'
    assert props['MemoryMax'] == 64 * 2**30 and props['MemorySwapMax'] == 0
    assert row['full32768_capacity_request_complete'] is True and row['scope'] == 'actual_capacity_owner_cgroup_MemoryPeak'
    return row


def source_pins():
    assert sha(POLICY_PACKET) == POLICY_PACKET_SHA
    packet = load(POLICY_PACKET)
    assert packet['CPU_checks_passed'] == 8 and packet['CUDA_initialized'] is False
    pins = dict(packet['source_sha256'])
    capacity = load(LAB / 'reports/single5090_capacity32k_v1_CPU_candidate.json')
    pins.update(capacity['source_sha256'])
    paths = (Path(__file__), Path(ordinary.__file__), Path(updated.__file__),
        POLICY_PACKET, Path(parent.__file__), Path(ownership.__file__), Path(parent.parent.__file__),
        Path(parent.lease.__file__), LAB / 'inventory/hardware.json', MODEL / 'chat_template.jinja',
        MODEL / 'tokenizer_config.json', LAB / 'adapters/native_current_head_scheduler_finish_v1.py',
        LAB / 'tests/test_single5090_native_policy_actor_parent_v1.py', updated.LEARNER_PACKET)
    pins.update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    import vllm30_v2_activation_v5 as activation
    installed = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
    for relative, original_sha, staged_sha in activation.PINNED.values():
        pins[str((installed / relative).relative_to(ROOT))] = original_sha
        pins[str((activation.STAGED / relative).relative_to(ROOT))] = staged_sha
    for relative, digest in activation.LAB_HELPER_PINS.items():
        pins[str((LAB / 'adapters' / relative).relative_to(ROOT))] = digest
    for relative, digest in pins.items():
        assert sha(ROOT / relative) == digest
    return pins


def build(config, capacity_spec, model_spec, ram=64, host_spec=None):
    assert IDENT is not None
    proof.checkpoint_gate(model_spec)
    capacity = capacity_prerequisite(capacity_spec)
    host_ram_gate(ram, host_spec, capacity_spec, capacity)
    export = None if config['policy_version'] == 'base' else updated.verify_actual_export(config)
    if export is None:
        assert config == policy_config()
    else:
        assert config['adapter_lora_id'] == 1
    pins = source_pins()
    specs = [capacity_spec, model_spec] + ([] if host_spec is None else [host_spec])
    capacity_root = Path(capacity_spec['path']).resolve().parent
    paths = [Path(spec['path']) for spec in specs] + [capacity_root / 'manifest.json', capacity_root / 'parent_owned_v1.json']
    if export is not None:
        paths += [Path(export['path']) / name for name in updated.adapter.FILES]
        pins.update(load(updated.LEARNER_PACKET)['source_sha256'])
    pins.update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    request = parent.request(OUT, [GPU], PORT, ram=ram, cpu=8, timeout=12000)
    request.update(per_gpu_peak_vram_gib_estimate=27.85,
        per_gpu_peak_vram_gib_estimate_by_index=[27.85], per_gpu_reserve_gib=2)
    return {'schema_version': 2, 'id': IDENT, 'unit': UNIT, 'root_authorized_once': True,
        'actor_manifest_kind': 'single5090_native_current_head_actor_v1', 'private_TMP': str(TMP),
        'command': ['/usr/bin/env', '--chdir=' + str(ROOT), str(ROOT / 'benchmarks/.venv/bin/python'),
            str(Path(__file__)), '--worker', '--manifest', str(OUT / 'manifest.json')],
        'actor_argv': actor_argv(config), 'resource_request': request, 'source_sha256': pins,
        'current_head_capture': copy.deepcopy(config), 'native_policy_geometry': copy.deepcopy(geometry.GEOMETRY),
        'actual_single5090_capacity': capacity_spec, 'current_checkpoint_full_hash_and_identity': model_spec,
        'actual_host_highwater': host_spec, 'host_RAM48_actual_highwater_required': ram == 48,
        'actual_export_identity': export, 'combined_context_ceiling': 32768,
        'strict_native_density_qualified': False, 'optimizer_admission': False,
        'actual_GPU_resume_verified_by_this_CPU_parent': False, 'full_resident_adapter_equivalence_claim': False,
        'scheduler_finish_wrapper_enabled': True,
        'scope': 'PP1 source admitted only; root must verify original HTTP strict head/all60 finish, actual loaded updated bytes, full32k policy reserve and consumer migration before training.'}


def environment(manifest, cache):
    env = {key: value for key, value in os.environ.items() if not key.startswith(('GRPO_LAB_', 'VLLM_'))}
    for key in ('PYTHONPATH', 'PYTHONHOME', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
        'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'VLLM_API_KEY', 'CUDA_VISIBLE_DEVICES'):
        env.pop(key, None)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(GPU), HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', TMPDIR=str(TMP), VLLM_RPC_BASE_PATH=str(TMP),
        VLLM_CACHE_ROOT=str(cache / 'vllm'), TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
        CUDA_CACHE_PATH=str(cache / 'cuda'), PYTHONPATH=str(SITE) + ':' + str(LAB / 'adapters'),
        PYTHONDONTWRITEBYTECODE='1', VLLM_USE_V2_MODEL_RUNNER='1', GRPO_LAB_V2_RESIDENT_ENABLE='1',
        GRPO_LAB_CURRENT_HEAD_MANIFEST=str(OUT / 'manifest.json'), GRPO_LAB_CAPTURE_DIR=str(OUT / 'capture'),
        GRPO_LAB_V2_IMPORT_DIR=str(OUT / 'imports'), GRPO_LAB_V2_RESIDENT_DIR=str(OUT / 'resident'))
    assert manifest['resource_request']['physical_gpu_indices'] == [GPU]
    return env


def worker(path):
    manifest = load(path)
    configure_namespace(manifest['id'], manifest['resource_request']['ports'][0], manifest['resource_request']['physical_gpu_indices'][0])
    assert path.resolve() == OUT / 'manifest.json' and manifest['unit'] == UNIT and manifest['private_TMP'] == str(TMP)
    assert os.environ.get('INVOCATION_ID') and UNIT in Path('/proc/self/cgroup').read_text()
    for relative, digest in manifest['source_sha256'].items():
        assert sha(ROOT / relative) == digest
    assert manifest['source_sha256'].get(str(PACKET.relative_to(ROOT))) == sha(PACKET)
    assert load(PACKET)['CPU_checks_passed'] == 8 and load(PACKET)['CUDA_initialized'] is False
    config = manifest['current_head_capture']
    rebuilt = build(config, manifest['actual_single5090_capacity'], manifest['current_checkpoint_full_hash_and_identity'],
        manifest['resource_request']['host_ram_peak_gib_estimate'], manifest['actual_host_highwater'])
    rebuilt = json.loads(json.dumps(rebuilt))
    assert all(manifest[key] == value for key, value in rebuilt.items() if key != 'source_sha256')
    assert not TMP.exists() and not TMP.is_symlink()
    TMP.mkdir(mode=0o700); info = TMP.stat()
    ownership.create(TMP / 'root_owned_acting_v1.json', {'id': IDENT, 'unit': UNIT,
        'invocation_id': os.environ['INVOCATION_ID'], 'uid': os.getuid(), 'device': info.st_dev, 'inode': info.st_ino})
    for name in ('imports', 'capture', 'resident', 'cache'):
        (OUT / name).mkdir(mode=0o700)
    ownership.create(OUT / 'server_config.json', {'argv': manifest['actor_argv'], 'physical_gpu_indices': [GPU],
        'max_model_len': 32768, 'adapter_state': 'none_loaded' if config['policy_version'] == 'base' else 'configured_id1_actual_selection_pending',
        'strict_native_density_qualified': False, 'scope': manifest['scope'], 'pid': os.getpid(),
        'invocation_id': os.environ['INVOCATION_ID'], 'native_policy_geometry': geometry.GEOMETRY})
    os.chdir(ROOT)
    os.execvpe(manifest['actor_argv'][0], manifest['actor_argv'], environment(manifest, OUT / 'cache'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id'); parser.add_argument('--port', type=int); parser.add_argument('--gpu', type=int)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--worker', action='store_true'); parser.add_argument('--manifest', type=Path)
    for name in ('capacity', 'model-receipt', 'host-highwater'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    parser.add_argument('--host-ram-gib', type=int, choices=(48, 64), default=64)
    parser.add_argument('--adapter', type=Path); parser.add_argument('--policy-version')
    parser.add_argument('--policy-alias'); parser.add_argument('--policy-checkpoint')
    args = parser.parse_args()
    if args.worker:
        assert not args.execute and args.manifest and not any((args.id, args.port, args.gpu is not None,
            args.capacity, args.model_receipt, args.host_highwater, args.adapter, args.policy_version,
            args.policy_alias, args.policy_checkpoint, args.packet_sha))
        worker(args.manifest); return
    assert args.manifest is None
    if args.id is None and not args.execute:
        assert not any((args.port, args.gpu is not None, args.capacity, args.model_receipt, args.host_highwater,
            args.adapter, args.policy_version, args.policy_alias, args.policy_checkpoint))
        print(json.dumps({'status': 'CPU_source_only_actual_capacity_required', 'GPU_actions': 0, 'HTTP_requests': 0,
            'required': ['--id', '--port', '--gpu', '--capacity', '--capacity-sha', '--model-receipt', '--model-receipt-sha'],
            'default_host_ram_gib': 64, 'host48_requires_actual_pinned_MemoryPeak_with8GiB_margin': True,
            'actual_capacity_gpu_indices_current_probe_supports': [1], 'launch_performed': False})); return
    configure_namespace(args.id, args.port, args.gpu)
    config = policy_config(args.adapter, args.policy_version, args.policy_alias, args.policy_checkpoint)
    def spec(path, digest):
        assert path is not None and type(digest) is str and re.fullmatch('[0-9a-f]{64}', digest), 'Actual path and SHA required'
        return {'path': str(path.resolve(strict=True)), 'sha256': digest}
    host = None if args.host_highwater is None else spec(args.host_highwater, args.host_highwater_sha)
    assert args.host_highwater is not None or args.host_highwater_sha is None
    manifest = build(config, spec(args.capacity, args.capacity_sha), spec(args.model_receipt, args.model_receipt_sha), args.host_ram_gib, host)
    if not args.execute:
        print(json.dumps({'status': 'CPU_actual_inputs_dry_no_actions', 'manifest': manifest, 'GPU_actions': 0, 'HTTP_requests': 0})); return
    assert args.packet_sha == sha(PACKET)
    packet = load(PACKET)
    assert packet['CPU_checks_passed'] == 8 and packet['CUDA_initialized'] is False
    parent.parent.verify_pins(packet['source_sha256'])
    manifest['source_sha256'].update(packet['source_sha256'])
    manifest['source_sha256'][str(PACKET.relative_to(ROOT))] = sha(PACKET)
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
        [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__': main()
