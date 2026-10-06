"""Fresh root-owned32k captured base actor for grounded K6 collection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_postupdate27_parallel_parent_v1 as parent
import qatservicev90_eval_parent_support_v1 as ownership

IDENT = 'RESUMACTING4090V2'
UNIT = 'grpo-lab-resumacting4090v2.service'
OUT = LAB / 'experiments' / IDENT
TMP = Path(f'/tmp/rsga4090v2-u{os.getuid()}')
MODEL = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
SITE = LAB / 'adapters/resume_acting_activation_site_v2'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actor_argv():
    return [str(ROOT / 'benchmarks/.venv/bin/vllm'), 'serve', str(MODEL),
        '--served-model-name', MODEL.name, '--host', '127.0.0.1', '--port', '8032',
        '--pipeline-parallel-size', '3', '--max-model-len', '32768',
        '--gpu-memory-utilization', '0.75', '--max-num-seqs', '1',
        '--enable-prefix-caching', '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4',
        '--reasoning-parser', 'gemma4', '--default-chat-template-kwargs', '{"enable_thinking":true}',
        '--language-model-only', '--enable-lora', '--max-lora-rank', '32', '--lora-dtype', 'bfloat16', '--logprobs-mode', 'raw_logprobs', '--no-async-scheduling',
        '--max-num-batched-tokens', '2048', '--compilation-config',
        '{"inductor_compile_config":{"emulate_precision_casts":true}}', '--kernel-config',
        '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}']


def model_identity():
    receipt = load(MODEL_RECEIPT)
    info = (MODEL / 'model.safetensors').stat()
    expected = receipt['current_file_identity']
    assert receipt['status'] == 'pass' and receipt['original_full_hash_matches'] is True
    assert receipt['sha256'] == '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
    assert (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == (
        expected['device'], expected['inode'], expected['size'], expected['mtime_ns'])
    return receipt


def build():
    model_identity()
    pins = {str(path.relative_to(ROOT)): sha(path) for path in (
        Path(__file__), Path(parent.__file__), Path(ownership.__file__), MODEL_RECEIPT,
        MODEL / 'config.json', MODEL / 'chat_template.jinja', MODEL / 'tokenizer_config.json',
        SITE / 'sitecustomize.py', LAB / 'adapters/qatservicev93_launcher.py',
        LAB / 'adapters/vllm30_v2_activation_v5.py', LAB / 'adapters/vllm30_v2_resident_hook_v5.py',
        LAB / 'adapters/vllm30_v2_resident_identity_32k_v1.py')}
    request = parent.request(OUT, [2, 3, 4], 8032, ram=64, cpu=8, timeout=7200)
    return {'id': IDENT, 'unit': UNIT, 'schema_version': 1,
        'command': ['/usr/bin/env', '--chdir=' + str(ROOT), '/usr/bin/python3', str(Path(__file__)),
                    '--worker', '--manifest', str(OUT / 'manifest.json')],
        'actor_argv': actor_argv(), 'resource_request': request, 'source_sha256': pins,
        'combined_context_ceiling': 32768, 'scope': 'Native-captured base acting policy and frozen external compactor; learner density gate remains pending.',
        'strict_native_density_qualified': False, 'optimizer_admission': False, 'raw_all3PP_capture_enabled': True}


def worker(path):
    assert path.resolve() == OUT / 'manifest.json'
    manifest = load(path)
    assert manifest['id'] == IDENT and manifest['unit'] == UNIT
    assert manifest['actor_argv'] == actor_argv()
    assert os.environ.get('INVOCATION_ID')
    assert UNIT in (Path('/proc/self/cgroup').read_text())
    for relative, expected in manifest['source_sha256'].items():
        assert sha(ROOT / relative) == expected
    model_identity()
    assert not TMP.exists() and not TMP.is_symlink()
    TMP.mkdir(mode=0o700)
    info = TMP.stat()
    ownership.create(TMP / 'root_owned_acting_v1.json', {
        'id': IDENT, 'unit': UNIT, 'invocation_id': os.environ['INVOCATION_ID'],
        'uid': os.getuid(), 'device': info.st_dev, 'inode': info.st_ino})
    for name in ('imports', 'capture', 'resident'):
        (OUT / name).mkdir(mode=0o700)
    cache = OUT / 'cache'
    cache.mkdir(mode=0o700)
    env = {key: value for key, value in os.environ.items() if not key.startswith('GRPO_LAB_')}
    for key in ('PYTHONPATH', 'PYTHONHOME', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'OPENAI_API_KEY',
                'ANTHROPIC_API_KEY', 'VLLM_API_KEY', 'VLLM_PP_LAYER_PARTITION'):
        env.pop(key, None)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='2,3,4', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', TMPDIR=str(TMP), VLLM_RPC_BASE_PATH=str(TMP),
        VLLM_CACHE_ROOT=str(cache / 'vllm'), TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
        CUDA_CACHE_PATH=str(cache / 'cuda'))
    env.update(PYTHONPATH=str(SITE) + ':' + str(LAB / 'adapters'),
        PYTHONDONTWRITEBYTECODE='1', GRPO_LAB_V2_RESIDENT_ENABLE='1',
        GRPO_LAB_CAPTURE_DIR=str(OUT / 'capture'), GRPO_LAB_V2_IMPORT_DIR=str(OUT / 'imports'),
        GRPO_LAB_V2_RESIDENT_DIR=str(OUT / 'resident'))
    ownership.create(OUT / 'server_config.json', {'argv': actor_argv(), 'physical_gpu_indices': [2, 3, 4],
        'max_model_len': 32768, 'adapter_state': 'none_loaded', 'strict_native_density_qualified': False,
        'scope': manifest['scope'], 'pid': os.getpid(), 'invocation_id': env['INVOCATION_ID']})
    os.chdir(ROOT)
    os.execvpe(manifest['actor_argv'][0], manifest['actor_argv'], env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.worker:
        assert not args.execute and args.manifest
        worker(args.manifest)
        return
    manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'id': IDENT,
            'resource_request': manifest['resource_request'], 'actor_argv': manifest['actor_argv']}))
        return
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
               [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__':
    main()
