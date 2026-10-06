"""Execute the frozen long-context research actor only inside its root-owned unit."""
import argparse
import os
from pathlib import Path
from controlled_resum_4090_common_v1 import ACTOR, ACTOR_UNIT, TMP, ROOT, load, owner_gate, p, require


def validate(manifest, plan):
    require(manifest['id'] == ACTOR.name and manifest['unit'] == ACTOR_UNIT
        and manifest['actor_argv'] == plan['actor']['argv']
        and manifest['resource_request']['physical_gpu_indices'] == [2, 3, 4]
        and manifest['research_max_model_len'] == 262144
        and manifest['canonical_matched_policy_qualified'] is False
        and manifest['strict_32768_resident_proof'] is False, 'Actor namespace/config collision')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    from controlled_resum_4090_common_v1 import PLAN
    require(args.manifest.resolve() == ACTOR / 'manifest.json', 'Exact new actor manifest required')
    manifest = owner_gate(args.manifest, ACTOR_UNIT)
    validate(manifest, load(PLAN))
    require(not TMP.exists() and len(str(TMP)) < 45, 'Private short TMP exists or is too long')
    TMP.mkdir(mode=0o700)
    cache = ACTOR / 'cache'
    cache.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GRPO_LAB_')}
    for name in ('PYTHONPATH', 'PYTHONHOME', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
                 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'VLLM_API_KEY', 'VLLM_PP_LAYER_PARTITION'):
        env.pop(name, None)
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='2,3,4',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TMPDIR=str(TMP),
        VLLM_RPC_BASE_PATH=str(TMP), VLLM_CACHE_ROOT=str(cache / 'vllm'),
        TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'), CUDA_CACHE_PATH=str(cache / 'cuda'))
    p.create(ACTOR / 'server_config.json', {'argv': manifest['actor_argv'],
        'model_path': manifest['actor_argv'][2], 'physical_gpu_indices': [2, 3, 4],
        'max_model_len': 262144, 'canonical_matched_policy_qualified': False,
        'strict_32768_resident_proof': False, 'adapter_state': 'none_loaded',
        'invocation_id': env['INVOCATION_ID'], 'pid': os.getpid()})
    os.chdir(ROOT)
    argv = manifest['actor_argv']
    os.execvpe(argv[0], argv, env)


if __name__ == '__main__':
    main()
