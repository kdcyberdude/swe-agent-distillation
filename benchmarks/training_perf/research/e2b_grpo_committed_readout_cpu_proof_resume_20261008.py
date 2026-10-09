"""Tiny prospective committed-row/archive proof; no actual outcome is read."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import e2b_grpo_committed_readout_resume_20261008 as reader
import e2b_grpo_session_readout_cpu_proof_resume_20261008 as previous

HERE = Path(__file__).resolve().parent
checks = []


def rejects(label, function):
    try:
        function()
    except (ValueError, KeyError, FileNotFoundError):
        checks.append(label)
    else:
        raise AssertionError('Expected rejection: ' + label)


def sample():
    identity = {'actor_worker_pid': 123, 'actor_uuid': 'GPU-synthetic0',
                'actor_alias': 'actor', 'adapter_sha256': 'a' * 64, 'adapter_id': 7}
    effective = dict.fromkeys(('allowed_token_mask', 'bad_words', 'thinking_budget', 'speculative_tokens',
        'structured_outputs', 'trace_decode', 'repetition_detection', 'allowed_token_ids_requested',
        'bad_words_requested', 'extra_args', 'all_greedy', 'logits_processors'), False)
    effective.update(temperature=1., top_p=None, top_k=None, no_penalties=True)
    step = {'sampled_token_id': 4, 'vocabulary_size': 10, 'raw_model_logprob': -1., 'sampling_logprob': -1.,
        'density_basis': 'e2b_observed_neutral_distribution_v2', 'passed': True,
        'full_vocab_logits_byte_equal': True, 'requested_and_effective_neutral': True,
        'raw_FP32_logits_sha256': 'b' * 64, 'actual_TopKTopP_input_sha256': 'b' * 64,
        'external_engine_request_id': 'chatcmpl-e2b-' + 'a' * 32,
        'engine_request_id': 'chatcmpl-e2b-' + 'a' * 32 + '-1234abcd',
        'actual_sampling_seed': 731731, 'prompt_ids_sha256': 'c' * 64, 'lora_alias': 'actor', 'lora_id': 7,
        'loaded_processors_observed': False, 'effective_used_fields': effective,
        'requested': {'temperature': 1., 'top_p': 1., 'top_k': 0, 'min_p': 0.,
            'presence_penalty': 0., 'frequency_penalty': 0., 'repetition_penalty': 1.},
        'actual_penalty_branch': {'called': True, 'no_penalties': True, 'returned_same_tensor': True,
            'before_sha256': 'd' * 64, 'after_sha256': 'd' * 64},
        'raw_penalty_metadata': {name: {'dtype': 'torch.float32', 'bits_hex': '00000000',
            'used_by_penalty_branch': False, 'value_text': '0.0'} for name in
            ('presence_penalties', 'frequency_penalties', 'repetition_penalties')},
        'legacy_capture_available': False, 'legacy_capture_step': None, 'legacy_capture_error': 'ValueError: retained',
        'commit_observation': {'worker_pid': 123, 'request_id': 'chatcmpl-e2b-' + 'a' * 32 + '-1234abcd',
            'row_index': 0, 'num_computed_tokens': 0, 'optimistic_seq_len': 2, 'request_num_tokens': 3,
            'discard': True, 'source': str(reader.RUNNER), 'source_sha256': reader.RUNNER_SHA,
            'scope': 'Actual native CPU discard mask at sampler call; checked unchanged after call'},
        'action_index': None, 'sampler_call_index': 0}
    valid = copy.deepcopy(step)
    valid.update(action_index=0, sampler_call_index=1)
    valid['commit_observation'].update(num_computed_tokens=2, optimistic_seq_len=3, discard=False)
    call = {'kind': 'e2b_actual_distribution_witness_v2', 'steps': [valid], 'discarded_prefill_steps': [step],
        'engine_request_id': step['external_engine_request_id'], 'internal_engine_request_id': step['engine_request_id'],
        'worker_pid': 123, 'CUDA_VISIBLE_DEVICES': 'GPU-synthetic0', 'request_seed': 731731,
        'all_passed': True, 'legacy_helper_changed': False,
        'committed_observer_sha256': reader.OBSERVER_SHA, 'all_sampled_calls_recorded': 2}
    return call, identity


def archive_fixture(directory):
    # Synthetic source bodies deliberately use tiny hashes instead of loading
    # the native runner/model. The real constants are bound in preparation.
    with patch.object(previous, 'reader', reader):
        job, plan, launch, receipt, packet = previous.fixture(directory)
    source_bodies = {str(reader.OBSERVER): b'synthetic observer', str(reader.RUNNER): b'synthetic runner'}
    digests = {path: hashlib.sha256(raw).hexdigest() for path, raw in source_bodies.items()}
    probe = {'pid': 8046, 'start_ticks': 3362, 'uid': 1000, 'cmdline_sha256': 'f' * 64,
        'cwd': '/synthetic', 'exe': '/synthetic/python', 'sole_compute_UUID': reader.EXCLUDED_UUID,
        'compute_GPU0_or_GPU2': False}
    raw = (json.dumps(probe) + '\n').encode()
    digest = hashlib.sha256(raw).hexdigest()
    source_bodies[str(reader.PROBE)] = raw
    digests[str(reader.PROBE)] = digest
    for path, raw in source_bodies.items():
        (job / 'sources' / digests[path]).write_bytes(raw)
    current = {'pid': 8046, 'start_ticks': 3362, 'UID': 1000, 'boot_id': 'synthetic-boot',
        'argv_sha256': 'f' * 64, 'cwd': '/synthetic', 'exe': '/synthetic/python',
        'allowed_training_graphics_gpus': [0], 'expected_sole_compute_uuid': reader.EXCLUDED_UUID}
    packet.update(source_sha256=digests, actor_overrides=['--worker-extension-cls',
        'e2b_committed_sampler_resume_20261008.CommittedCycleWitness'], graphics_session=current,
        graphics_epoch_rebinding={'root_compute_probe': {'path': str(reader.PROBE), 'sha256': digest},
            'previous_qualified_identity': {**current, 'pid': 8219, 'start_ticks': 3158}},
        committed_sampler_policy={'observer': str(reader.OBSERVER), 'observer_sha256': digests[str(reader.OBSERVER)],
            'native_runner': str(reader.RUNNER), 'native_runner_sha256': digests[str(reader.RUNNER)],
            'max_discarded_prefill_calls': 32, 'all_raw_calls_retained': True,
            'only_nondiscarded_calls_are_actions': True, 'all_committed_ID_and_terminal_checks_unchanged': True,
            'sampler_or_model_arithmetic_changes': False, 'old_extra_prefix_mismatch_qualified': False})
    def archive(value):
        body = (json.dumps(value) + '\n').encode()
        value_sha = hashlib.sha256(body).hexdigest()
        (job / 'sources' / value_sha).write_bytes(body)
        return value_sha
    packet_sha = archive(packet)
    manifest = reader.read(job / 'job.json')
    root = reader.read(job / 'sources' / plan['expected']['root_admission']['sha256'])
    root['packet_sha256'] = packet_sha
    root_sha = archive(root)
    manifest['root_lifecycle_admission_sha256'] = root_sha
    manifest['source_sha256'].update(digests)
    manifest['source_sha256'].update({'/source/packet.json': packet_sha, '/source/root.json': root_sha})
    previous.write(job / 'job.json', manifest)
    launch.update(source_sha256=manifest['source_sha256'], job_sha256=reader.sha(job / 'job.json'))
    previous.write(job / 'launch.json', launch)
    plan['expected']['packet']['sha256'] = packet_sha
    plan['expected']['root_admission']['sha256'] = root_sha
    plan['expected']['manifest']['sha256'] = launch['job_sha256']
    return job, plan, launch, packet, digests


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    result = subprocess.run([sys.executable, reader.__file__, '--plan', '/missing', '--job', '/missing'],
        check=True, capture_output=True, text=True, timeout=10)
    assert json.loads(result.stdout)['status'] == 'prepared_only'
    checks.append('default-off never reads nonexistent plan/job/outcomes')
    old = ast.parse((HERE / 'e2b_grpo_session_readout_resume_20261008.py').read_text())
    new = ast.parse(Path(reader.__file__).read_text())
    for name in ('read', 'pin', 'admission', 'roles', 'main'):
        a = next(node for node in old.body if isinstance(node, ast.FunctionDef) and node.name == name)
        b = next(node for node in new.body if isinstance(node, ast.FunctionDef) and node.name == name)
        assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
        checks.append('unchanged original session ' + name + ' AST')
    call, identity = sample()
    assessed = reader.committed(call, identity)
    assert assessed['committed_actions'] == 1 and assessed['discarded_prefill_samples'] == 1
    checks.append('native discard-mask row is independently checked and never becomes an action')
    cases = [
        ('missing native row accounting', lambda c: c.pop('discarded_prefill_steps')),
        ('changed raw call count', lambda c: c.update(all_sampled_calls_recorded=1)),
        ('foreign observer', lambda c: c.update(committed_observer_sha256='f' * 64)),
        ('duplicate actual call index', lambda c: c['steps'][0].update(sampler_call_index=0)),
        ('discarded row consumed action index', lambda c: c['discarded_prefill_steps'][0].update(action_index=0)),
        ('false discarded predicate', lambda c: c['discarded_prefill_steps'][0]['commit_observation'].update(discard=False)),
        ('optimistic sequence beyond native tokens', lambda c: c['steps'][0]['commit_observation'].update(optimistic_seq_len=4)),
        ('boolean sequence length', lambda c: c['steps'][0]['commit_observation'].update(num_computed_tokens=False)),
        ('foreign row request', lambda c: c['discarded_prefill_steps'][0]['commit_observation'].update(request_id='foreign')),
        ('discarded nonneutral top-p', lambda c: c['discarded_prefill_steps'][0]['requested'].update(top_p=.9)),
        ('discarded changed logits', lambda c: c['discarded_prefill_steps'][0].update(actual_TopKTopP_input_sha256='e' * 64)),
        ('discarded nonfinite q', lambda c: c['discarded_prefill_steps'][0].update(sampling_logprob=float('nan'))),
        ('discarded foreign seed', lambda c: c['discarded_prefill_steps'][0].update(actual_sampling_seed=99)),
        ('discarded hidden penalty branch', lambda c: c['discarded_prefill_steps'][0]['actual_penalty_branch'].update(returned_same_tensor=False)),
        ('discarded altered adapter', lambda c: c['discarded_prefill_steps'][0].update(lora_id=8)),
        ('old failure hidden by legacy status', lambda c: c['discarded_prefill_steps'][0].update(legacy_capture_error=None)),
    ]
    for name, mutate in cases:
        bad = copy.deepcopy(call)
        mutate(bad)
        rejects(name, lambda: reader.committed(bad, identity))
    with tempfile.TemporaryDirectory() as temporary:
        job, plan, launch, packet, digests = archive_fixture(Path(temporary))
        with patch.object(reader, 'OBSERVER_SHA', digests[str(reader.OBSERVER)]), \
             patch.object(reader, 'RUNNER_SHA', digests[str(reader.RUNNER)]), \
             patch.object(reader, 'PROBE_SHA', digests[str(reader.PROBE)]):
            reader.admission(job, plan)
            reader.committed_packet(job, packet)
            checks.append('full tiny actual queue/source/root/archive admission plus new packet graphics/sampler contract')
            bad = copy.deepcopy(packet)
            bad['graphics_session']['start_ticks'] += 1
            rejects('recycled graphics epoch cannot replace exact probe', lambda: reader.committed_packet(job, bad))
            bad = copy.deepcopy(packet)
            bad['graphics_session']['allowed_training_graphics_gpus'] = [0, 2]
            rejects('graphics exception cannot widen to learner GPU', lambda: reader.committed_packet(job, bad))
            missing = reader.assess(job, plan)
            assert not missing['complete_cycle_mechanics_supported'] and not missing['training_quality_qualified']
            checks.append('admitted missing parent remains failure with no sampler or cycle qualification')
    assert 'torch' not in sys.modules and 'pynvml' not in sys.modules and 'numpy' not in sys.modules
    checks.append('stdlib only no actual candidate outputs/source archives/framework/GPU reads')
    preparation = HERE / 'e2b-grpo-committed-readout-resume-20261008-preparation-v1.json'
    report = {'schema': 'e2b_GRPO_committed_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'reader_sha256': reader.sha(reader.__file__), 'preparation_sha256': reader.sha(preparation),
        'proof_source_sha256': reader.sha(__file__), 'seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'current_actual_outcome_reads': 0,
        'GPU_calls': 0, 'framework_imports': 0,
        'scope': 'New raw-row/source/graphics/archive guards exercised on tiny synthetic records; old session admission/roles/main AST exact. Existing objective, real HTTP/terminal/episode/energy/restore verifier unchanged and not repeated. Synthetic source hashes replace native runner bodies; no model/current outcome payloads loaded.'}
    output = HERE / 'e2b-grpo-committed-readout-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'path': str(output), 'sha256': reader.sha(output), 'checks': len(checks)}))


if __name__ == '__main__':
    main()
