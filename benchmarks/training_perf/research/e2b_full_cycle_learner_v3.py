"""Bounded single-GPU callbacks for the prepared E2B cycle core.

No model/CUDA initialization at import. A parent owns the actor, fresh group,
leases and child deadline. Current actor/native density qualification is required
before either loading or updating. This is diagnostic, not a32k capacity claim.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from e2b_public_episode_v1 import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = HERE/'e2b-grpo-full-cycle-entry-v5.py'
CORE_SHA = '21f6670b3ce9093bb342723baedcbdb972545ac87d21007e77c07391e3126fcd'
ARITHMETIC = 'default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1'
READER = HERE/'e2b_chat_fp32_attention_v3_readout.py'
GPU2 = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def core():
    require(sha(CORE) == CORE_SHA, 'Prepared cycle core changed')
    spec = importlib.util.spec_from_file_location('_e2b_cycle_learner_core', CORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reviewed_density(packet, proof):
    reader = packet['density_reader']
    require(Path(reader['path']) == READER and sha(READER) == reader['sha256']
            == packet['source_sha256'].get(str(READER)), 'Pinned independent NEW two-chat reader required')
    raw = proof['raw_record_source']
    raw_path = Path(raw['path'])
    require(raw_path.name == 'chat-density.json' and raw_path.parent.name == 'worker'
            and sha(raw_path) == raw['sha256'], 'Original actual two-chat job record changed')
    spec = importlib.util.spec_from_file_location('_e2b_two_chat_admission_reader', READER)
    reader_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader_module)
    reviewed = reader_module.detailed(raw_path.parent.parent)
    require(set(reviewed) == set(proof) and all(proof[key] == value for key, value in reviewed.items()
            if key != 'CPU_seconds'), 'Independent two-chat raw readout differs from retained proof')
    return reviewed


def preflight(packet, document):
    # Fail before any framework/model import. Old failed/four-row proofs remain
    # rejected; this NEW identity requires two genuinely completed actual chats.
    source = packet['density_qualification']
    proof_path = Path(source['path'])
    require(sha(proof_path) == source['sha256'], 'Density qualification source changed')
    proof = json.loads(proof_path.read_text())
    require(proof.get('schema') == 'e2b_actual_chat_FP32_attention_independent_readout_v3'
            and proof.get('status') == 'two_chat_density_pass' and proof.get('arithmetic_mode') == ARITHMETIC
            and proof.get('completed_rows') == proof.get('expected_rows') == 2,
            'NEW actual two-chat FP32-attention qualification required before learner load')
    require(isinstance(packet.get('graphics_session'), dict) and bool(packet['graphics_session'])
            and proof.get('qualified_graphics_session') == packet['graphics_session'],
            'Explicit qualified graphics session must match the packet exactly')
    require(all(proof.get(key) is True for key in ('all_actions_captured', 'engine_terminal_verified',
            'native_density_passed', 'resident_adapter_verified', 'representative_two_chat_density_supported',
            'both_raw_numerical_gates_passed', 'owned_cleanup_verified'))
            and proof.get('request_max_tokens') == 512 and proof.get('thresholds_unchanged') == {'mean': .02, 'max': .10},
            'Complete unchanged-limit actual sampler/terminal/head/resident evidence required')
    rows = proof.get('observations', [])
    require(len(rows) == 2 and [row['mode'] for row in rows] == ['base', 'adapter']
            and all(row['generated_tokens'] > 0 and row['requested_max_tokens'] == 512
                    and row['raw_distribution_and_masks_verified'] for row in rows)
            and rows[1]['resident_nonzero_adapter_bytes_verified'], 'Both actual natural chats and nonzero adapter required')
    head = proof.get('realized_FP32_head')
    require(isinstance(head, dict) and head.get('realized_head_dtype') == 'torch.float32',
            'Actual realized FP32 head proof required')
    require(packet['identity']['arithmetic_mode'] == ARITHMETIC
            and packet['identity']['sampler_contract'] == 'e2b_observed_neutral_distribution_v2'
            and packet['identity']['head_dtype'] == 'float32'
            and proof['actor_recipe'] == packet['qualified_actor_recipe']
            and proof['actor_recipe_sha256'] == packet['actor_recipe_sha256']
            and proof['adapter_sha256'] == packet['identity']['adapter_sha256'],
            'Qualified recipe/arithmetic/acting adapter identity differs')
    require(packet['learner_sequence_max'] == 8192 and document['actor_identity'] == packet['identity']
            and document['cycle_id'] == packet['cycle_id'], 'Bounded learner/exact fresh actor epoch required')
    require(all(len(segment['input_ids']) <= 8192 for row in document['rollouts'] for segment in row['segments']),
            'Diagnostic8192 learner ceiling exceeded;32k is not yet qualified')
    required_sources = (Path(__file__), CORE, HERE/'e2b_grpo_native_v4.py', HERE/'e2b_grpo_native_v3.py',
        HERE/'e2b_grpo_native_v2.py', HERE/'e2b_attention_candidate_v1_integration.py',
        HERE/'e2b_fp32_head_autograd_v1.py', HERE/'e2b_stable_selected_logprob_v1.py', ROOT/'benchmarks/resum_training.py', READER)
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in required_sources),
            'Complete NEW learner/native/core/objective/reader source fingerprint required')
    require(bool(proof.get('runtime_source_sha256')) and bool(proof.get('evidence_sha256'))
            and all(packet['source_sha256'].get(path) == digest for path, digest in proof['runtime_source_sha256'].items()),
            'Qualified actual runtime source bindings absent/changed')
    for path, digest in packet['source_sha256'].items():
        require(sha(path) == digest, 'Prepared learner source changed: '+path)
    return reviewed_density(packet, proof)


def represented_state(value):
    """Device-independent adapter/Adam/RNG diagnostic; retain original resume too."""
    import torch
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().contiguous()
        return {'dtype': str(raw.dtype), 'shape': list(raw.shape),
                'sha256': hashlib.sha256(raw.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    if isinstance(value, dict):
        return [[type(key).__name__, str(key), represented_state(value[key])]
                for key in sorted(value, key=lambda item: (type(item).__name__, str(item)))]
    if isinstance(value, (list, tuple)):
        return [represented_state(item) for item in value]
    if value is None or type(value) in (int, float, bool, str):
        return value
    raise ValueError('Unexpected optimizer/resume value: '+type(value).__name__)


def adapter_weights(policy, helper):
    return {helper.objective.peft_key(name): parameter.detach().cpu().contiguous()
            for name, parameter in policy.named_parameters() if parameter.requires_grad}


def load_adapter(policy, helper, path, digest):
    import torch
    from safetensors.torch import load_file
    require(sha(path) == digest, 'Frozen acting adapter file changed')
    weights = load_file(str(path), device='cpu')
    params = {helper.objective.peft_key(name): parameter for name, parameter in policy.named_parameters() if parameter.requires_grad}
    require(set(weights) == set(params) and len(params) == 100, 'Actual35q/15v native adapter topology required')
    with torch.no_grad():
        for name, parameter in params.items():
            tensor = weights[name]
            require(tensor.dtype == parameter.dtype == torch.bfloat16 and tensor.shape == parameter.shape
                    and bool(torch.isfinite(tensor).all()), 'Original represented BF16 adapter mismatch')
            parameter.copy_(tensor)


def state(policy, optimizer):
    import torch
    return represented_state({'adapters': {name: parameter for name, parameter in policy.named_parameters() if parameter.requires_grad},
        'optimizer': optimizer.state_dict(), 'consumed_groups': getattr(optimizer, '_e2b_consumed_groups', []),
        'CPU_RNG': torch.random.get_rng_state(), 'GPU_RNG': torch.cuda.get_rng_state(0)})


def _run_admitted(args, packet, document):
    api = core()
    rollouts = api.validate_group(document, identity=packet['identity'])
    require(os.environ['CUDA_VISIBLE_DEVICES'] == GPU2 and set(os.sched_getaffinity(0)) <= {8, 9, 10, 11},
            'Parent must expose physicalGPU2 and four declared learner CPU cores only')
    from e2b_actor_density_v1 import inherited_leases
    inherited_leases((0, 2))
    import torch
    from safetensors.torch import load_file
    require(torch.cuda.device_count() == 1, 'Exactly one admitted learner GPU required')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    helper = api.native()
    began = time.monotonic()
    policy = helper.make_policy(device='cuda:0')
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=1e-5)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    if args.phase == 'update':
        load_adapter(policy, helper, packet['initial_adapter']['path'], packet['identity']['adapter_sha256'])
        loaded = time.monotonic()
        result = api.train_one_group(policy, rollouts, optimizer, prepared_sha256=sha(args.group))
        torch.cuda.synchronize()
        updated = time.monotonic()
        resume = output/'resume.pt'
        resume_sha = api.save_resume(policy, optimizer, resume, identity=packet['identity'], cycle_id=packet['cycle_id'],
                                    steps=result['optimizer_steps'])
        manifest = api.export_actor_adapter(policy, output/'actor-adapter', identity=packet['identity'])
        actual_state = state(policy, optimizer)
        write(output/'state.json', actual_state)
        result.update(adapter_sha256=manifest['safetensors_file_sha256'], adapter_directory=str((output/'actor-adapter').resolve()),
            adapter_manifest=manifest, resume={'path': str(resume.resolve()), 'sha256': resume_sha},
            state_source={'path': str((output/'state.json').resolve()), 'sha256': sha(output/'state.json')},
            model_load_seconds=loaded-began, audit_and_training_seconds=updated-loaded,
            learner_wall_seconds=time.monotonic()-began, fresh_process=True, worker_pid=os.getpid(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            training_quality_qualified=False, balanced32k_qualified=False)
    else:
        exported = json.loads(args.export_input.read_text())
        resume = exported['resume']
        require(sha(resume['path']) == resume['sha256'], 'Original resume changed')
        require(sha(exported['state_source']['path']) == exported['state_source']['sha256'], 'Original measured state changed')
        steps = api.restore_resume(policy, optimizer, resume['path'], identity=packet['identity'], cycle_id=packet['cycle_id'])
        actual_state = state(policy, optimizer)
        require(actual_state == json.loads(Path(exported['state_source']['path']).read_text()),
                'Fresh learner adapter/Adam/consumed-group/RNG bytes differ')
        directory = Path(exported['adapter_directory'])
        require(sha(directory/'adapter_model.safetensors') == exported['adapter_sha256'], 'Exported actor adapter changed')
        expected = load_file(str(directory/'adapter_model.safetensors'), device='cpu')
        actual = adapter_weights(policy, helper)
        require(set(actual) == set(expected) and all(torch.equal(actual[k].view(torch.uint8), expected[k].view(torch.uint8)) for k in actual),
                'Fresh native learner does not restore the exported actor adapter bytes')
        result = {'adapter_sha256': exported['adapter_sha256'], 'optimizer_steps': steps,
            'adam_restored': True, 'rank_rng_restored': True, 'fresh_process': os.getpid() != exported['worker_pid'],
            'worker_pid': os.getpid(), 'learner_wall_seconds': time.monotonic()-began,
            'scope': 'Independent process restored full BF16 adapter/Adam/CPU-GPU RNG and consumed-group state; no extra update'}
    write(output/'learner-result.json', result)


def run(args, packet, document):
    preflight(packet, document)
    helper = core().native()
    calls = None
    completed = False
    try:
        # The global attention registry remains installed through checkpoint
        # backward, optimizer/export and fresh restore; no score-only scope.
        with helper.arithmetic_context() as calls:
            _run_admitted(args, packet, document)
            completed = True
    finally:
        if args.output.exists():
            write(args.output/'arithmetic-context.json', {'arithmetic_mode': ARITHMETIC,
                'phase': args.phase, 'completed': completed, 'attention_calls': calls or [],
                'attention_calls_observed': len(calls or []), 'core_sha256': CORE_SHA,
                'scope': 'Actual operation ledger; restore without forward does not qualify restored arithmetic.',
                'training_quality_qualified': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['update', 'restore'], required=True)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--group', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--export-input', type=Path)
    args = parser.parse_args()
    require((args.phase == 'restore') == (args.export_input is not None), 'Restore requires the original learner export receipt')
    run(args, json.loads(args.packet.read_text()), json.loads(args.group.read_text()))


if __name__ == '__main__':
    main()
