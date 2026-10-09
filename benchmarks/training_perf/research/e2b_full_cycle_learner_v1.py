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
CORE = HERE/'e2b-grpo-full-cycle-entry-v4.py'
CORE_SHA = '6fada879c013177f959f7618915d54ecb88eb3e06ef234e15be3f649d82be464'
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


def preflight(packet, document):
    # Read the independently retained proof before importing torch/CUDA. The
    # current V5 proof deliberately fails this gate; no update is yet admitted.
    proof_path = Path(packet['density_qualification']['path'])
    require(sha(proof_path) == packet['density_qualification']['sha256'], 'Density qualification source changed')
    proof = json.loads(proof_path.read_text())
    require(proof['status'] == 'density_pilot_pass' and proof['completed_rows'] == proof['expected_rows'] == 4
            and proof['resident_actor_adapter_bytes_verified'] and proof['effective_sampler_tap_measured'],
            'Live actor/native density and actual resident adapter must qualify before a learner load')
    require(packet['learner_sequence_max'] == 8192 and document['actor_identity'] == packet['identity']
            and document['cycle_id'] == packet['cycle_id'], 'Bounded learner/exact fresh actor epoch required')
    require(all(len(segment['input_ids']) <= 8192 for row in document['rollouts'] for segment in row['segments']),
            'Diagnostic8192 learner ceiling exceeded;32k is not yet qualified')
    for path, digest in packet['source_sha256'].items():
        require(sha(path) == digest, 'Prepared learner source changed: '+path)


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


def run(args, packet, document):
    preflight(packet, document)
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
