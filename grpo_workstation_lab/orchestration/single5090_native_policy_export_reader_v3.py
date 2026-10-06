"""Original V4/V5 exports or the exact reviewed three-owner V6 export."""
from types import FunctionType
import single5090_native_policy_export_reader_v2 as previous
for name, value in previous.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
import PP1_three_actor_K6_gate_v1 as gate


def verify_actual_export(config):
    directory = Path(config['adapter_directory']); state = load(directory / 'training_state.json')
    if state['contract']['kind'] != 'resum_grpo_training_native_value_v6': return previous.verify_actual_export(config)
    import resum_grpo_training_native_value_v6 as learner
    packet = load(gate.PACKET)
    assert packet['kind'] == 'PP1_three_actor_K6_v1_CPU_candidate' and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
    assert all(sha(ROOT / path) == digest for path, digest in packet['source_sha256'].items())
    learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
    identity = adapter.export_identity({'current_head_capture': config})
    assert state['contract'] == learner.CONTRACT and state['source_sha256'] == packet['source_sha256']
    assert set(state['rank_state_sha256']) == set(map(str, range(6)))
    for rank, hashes in state['rank_state_sha256'].items():
        assert set(hashes) == {'optimizer', 'rng'}
        for name, digest in hashes.items(): assert sha(directory / f'{name}-rank{rank}.pt') == digest
    return identity

configure_actual_export = FunctionType(previous.configure_actual_export.__code__, globals(),
    previous.configure_actual_export.__name__, previous.configure_actual_export.__defaults__)
