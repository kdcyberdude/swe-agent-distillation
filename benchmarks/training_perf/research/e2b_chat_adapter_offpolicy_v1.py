"""One saved adapter511 score; raw correspondence failures remain evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from e2b_actor_density_v1 import UUIDS, require, sha, write, comparisons, inherited_leases
from e2b_chat_fp32_attention_v1_protocol import ARITHMETIC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); packet = json.loads(args.packet.read_text())
    inherited_leases((2,))
    require(os.environ['CUDA_VISIBLE_DEVICES'] == UUIDS[2] and len(os.sched_getaffinity(0)) == 4,
            'Only GPU2/four admitted queue cores required')
    for path, digest in packet['source_sha256'].items():
        require(sha(path) == digest, 'Pinned source/evidence changed: ' + path)
    args.output.mkdir(exist_ok=True); began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('80s adapter score deadline')))
    signal.setitimer(signal.ITIMER_REAL, 80)
    import torch
    from safetensors.torch import load_file
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(21 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    flags = lambda: [getattr(owner, key) for owner, key in native.PRECISION_FLAGS]
    initial = flags(); original_attention = gemma.eager_attention_forward
    require(initial == packet['original_body_flags'] == [False, True, True, True], 'Original body flags required')
    require(torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability(0)) == [8, 9], 'One SM89 GPU required')
    checkpoint = Path(packet['checkpoint_identity']['path']); stat = checkpoint.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == packet['checkpoint_identity']['stat'],
            'Same source-bound full checkpoint required')
    record = {'schema': 'e2b_actual_chat_adapter_offpolicy_v1', 'status': 'starting',
        'arithmetic_mode': ARITHMETIC, 'physical_gpu': 2, 'UUID': UUIDS[2], 'SM': [8, 9],
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'packet_sha256': sha(args.packet),
        'request_id': packet['case']['request_id'], 'original_body_flags': initial,
        'retained_base_replayed': False, 'actor_restarted': False, 'new_generation': False,
        'optimizer_steps': 0, 'wholecycle_admission': False, 'training_quality': 'UNMEASURED'}
    try:
        policy = native.make_policy(device='cuda:0'); policy.eval(); loaded = time.monotonic()
        parameters = {n: p for n, p in policy.named_parameters() if p.requires_grad}
        require(len(parameters) == 100 and len(policy.adapter_target_names) == 50 and
            all(bool((p == 0).all()) for n, p in parameters.items() if n.endswith('lora_B.weight')),
            'Original seeded zeroB adapter topology required before exact source load')
        source = packet['adapter']
        require(sha(source['source_full_adapters']) == source['source_full_adapters_sha256'], 'Full adapter source changed')
        raw = load_file(source['source_full_adapters'], device='cpu')
        weights = {n.removeprefix('module.'): t for n, t in raw.items()}
        require(len(weights) == len(raw) == 100 and set(weights) == set(parameters), 'Full adapter names differ')
        fingerprints = {}; nonzero_B = 0
        with torch.no_grad():
            for name, parameter in parameters.items():
                value = weights[name]
                require(value.shape == parameter.shape and value.dtype == parameter.dtype == torch.bfloat16 and
                        bool(torch.isfinite(value).all()), 'Full adapter shape/dtype/finite binding differs')
                parameter.copy_(value.to(parameter.device))
                actual = parameter.detach().cpu().contiguous()
                require(torch.equal(actual, value), 'Actual native adapter bytes differ')
                fingerprints[name] = {'shape': list(actual.shape), 'dtype': str(actual.dtype),
                    'sha256': hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()}
                if name.endswith('lora_B.weight'): nonzero_B += int(torch.count_nonzero(actual))
        require(nonzero_B > 0, 'Actual nonzero B source was not loaded')
        record.update(loading_seconds=loaded-began, native_adapter_source_sha256=source['source_full_adapters_sha256'],
            native_adapter_tensor_fingerprints=fingerprints, actual_nonzero_B_elements=nonzero_B)
        del weights, raw
        segment = native.objective.Segment.from_dict(packet['case']['segment'])
        require(len(segment.input_ids) == 624 and segment.action_count == 511 and
                list(segment.action_mask) == [False] * 113 + [True] * 511, 'Only original113+511 actual chat IDs')
        with installed_attention() as calls, torch.no_grad():
            scores = native.score_selected_actions(policy, segment, chunk_size=128).cpu().tolist()
        require([call['layer_idx'] for call in calls] == list(range(35)) and flags() == initial,
                'Complete actual attention coverage/body flags differ')
        comparison = comparisons(packet['case']['actor_scores'], scores)
        record.update(status='adapter_behavior_evidence_complete', input_ids=list(segment.input_ids),
            action_mask=list(segment.action_mask), adapter_scores=scores, comparison=comparison,
            actual_attention_calls=calls, selected_head_chunks=[128,128,128,127],
            config_use_cache=policy.config.use_cache,
            retained_base_comparison=packet['retained_base_comparison'],
            old_two_chat_density_pass=False, gradient_qualification=False)
    except Exception as error:
        record.update(status='failed', error=type(error).__name__ + ': ' + str(error)); raise
    finally:
        torch.cuda.synchronize(); signal.setitimer(signal.ITIMER_REAL, 0)
        record.update(worker_seconds=time.monotonic()-began, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            body_flags_restored=flags() == initial, attention_restored=gemma.eager_attention_forward is original_attention,
            scope='One saved nonzero-adapter511 score; original base450 and actual actor evidence reused. '
                  'Raw .02/.10 diagnostic retained, no old two-chat pass or off-policy runtime admission.')
        write(args.output/'adapter-offpolicy.json', record)
        require(record['peak_reserved_bytes'] <= 21 * 2**30, 'Native reserved memory cap exceeded')


if __name__ == '__main__': main()
