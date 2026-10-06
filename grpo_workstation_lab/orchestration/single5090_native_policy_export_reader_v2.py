"""Exact original V4 export or sealed V5 export; adapter bytes stay original."""
from pathlib import Path
import re

import resume_head_updated_acting_actor_parent_v1 as original
import single5090_native_K6_launch_chain_gate_v1 as gate

adapter, sha, load, ROOT = original.adapter, original.sha, original.load, original.ROOT
LEARNER_PACKET = gate.LEARNER_PACKET
LEARNER_PACKET_SHA = gate.LEARNER_PACKET_SHA


def verify_actual_export(config):
    directory = Path(config['adapter_directory'])
    state = load(directory / 'training_state.json')
    if state['contract']['kind'] == 'resum_grpo_training_native_value_v4':
        return original.verify_actual_export(config)
    assert state['contract']['kind'] == 'resum_grpo_training_native_value_v5', 'Only exact V4 or V5 export supported'
    import resum_grpo_training_native_value_v5 as learner
    assert sha(LEARNER_PACKET) == LEARNER_PACKET_SHA
    packet = load(LEARNER_PACKET)
    assert all(sha(ROOT / path) == digest for path, digest in packet['source_sha256'].items())
    learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
    identity = adapter.export_identity({'current_head_capture': config})
    assert state['contract'] == learner.CONTRACT and state['source_sha256'] == packet['source_sha256']
    for rank, hashes in state['rank_state_sha256'].items():
        for name, digest in hashes.items(): assert sha(directory / f'{name}-rank{rank}.pt') == digest
    return identity


def configure_actual_export(directory, version, alias, checkpoint, pinned_files=None):
    directory = Path(directory)
    assert directory.is_absolute() and directory.resolve(strict=True) == directory
    assert type(alias) is str and alias and '=' not in alias and not any(c.isspace() for c in alias)
    assert type(version) is str and version != 'base' and re.fullmatch('[0-9a-f]{64}', checkpoint)
    files = pinned_files if pinned_files is not None else {name: sha(directory / name) for name in adapter.FILES}
    config = {'enabled': True, 'density_basis': adapter.BASIS, 'policy_version': version, 'policy_alias': alias,
        'policy_checkpoint': checkpoint, 'base_checkpoint_sha256': adapter.BASE_SHA, 'single_update_only': True,
        'combined_token_ceiling': 32768, 'adapter_directory': str(directory), 'adapter_lora_id': 1,
        'adapter_files_sha256': files}
    verify_actual_export(config)
    return config
