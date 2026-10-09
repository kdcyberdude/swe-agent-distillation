"""CPU-only retained-input projection, tokenizer parity and summary parser proof."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
from contextlib import contextmanager
from datetime import datetime

import e2b_summary_visible_projection_resume_20261008 as candidate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN7_K6_collectors_resume_20261008_gpu0_v3'
READOUT = HERE / 'e2b-next-TRAIN-group-readout-resume-20261008-result-v2.json'
READOUT_SHA = '7945efc1d85aa96599dc65868722af126bda452f9cb82caf37cf71e7393daebe'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def ref(path):
    return {'path': str(path), 'sha256': candidate.basis.sha(path)}


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-packet', type=Path, required=True)
    args = parser.parse_args()
    require = candidate.basis.require
    require(not args.output.exists() and not args.replay_packet.exists(), 'Fresh CPU audit artifacts required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('USE_TORCH') == '0'
            and len(os.sched_getaffinity(0)) == 1, 'One-core no-CUDA/no-Torch CPU audit required')
    require(all(os.environ.get(name) == '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'One math thread required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Projection CPU audit110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    started = time.monotonic()
    from minisweagent.models.litellm_model import LitellmModel
    import jinja2
    import jinja2.ext
    import jinja2.nodes
    import jinja2.runtime
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from packaging import version
    from tokenizers import Tokenizer
    require('torch' not in sys.modules, 'CPU helper/tokenizer must not import Torch')
    actual_model = LitellmModel(model_name='hosted_vllm/e2b-density-sft-nonzero-v1',
                               set_cache_control=None, cost_tracking='ignore_errors')
    prepare = actual_model._prepare_messages_for_api
    require(Path(prepare.__func__.__code__.co_filename).resolve() == candidate.PREPARE,
            'Actual original mini-SWE preparation helper required')
    tokenizer_path = ROOT / 'models/gemma-4-E2B-it'
    compiler_source = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/utils/chat_template_utils.py'
    compiler_text = compiler_source.read_text()
    compiler_node = next(node for node in ast.parse(compiler_text).body
                         if isinstance(node, ast.FunctionDef) and node.name == '_cached_compile_jinja_template')
    # Execute the exact installed pure Jinja compiler body without importing the
    # transformers package, whose initialization imports Torch in this version.
    compiler_scope = {'jinja2': jinja2, 'json': json, 'datetime': datetime,
                      'version': version, 'contextmanager': contextmanager,
                      'Extension': Extension, 'ImmutableSandboxedEnvironment': ImmutableSandboxedEnvironment,
                      'is_jinja_available': lambda: True}
    exec(compile(ast.get_source_segment(compiler_text, compiler_node), str(compiler_source), 'exec'), compiler_scope)
    template = compiler_scope['_cached_compile_jinja_template']((tokenizer_path / 'chat_template.jinja').read_text())
    tokenizer = Tokenizer.from_file(str(tokenizer_path / 'tokenizer.json'))
    tokenizer_config = read(tokenizer_path / 'tokenizer_config.json')
    def tokenize(messages, *, tools=False):
        require(tools is False, 'Summary tokenizer operation must have no tools')
        # vLLM's detected OpenAI content format wraps system/user strings in
        # text parts before applying this multimodal-capable template. Require
        # this exact summary-only branch, then verify every archived token ID.
        require(all(row['role'] in ('system', 'user') and isinstance(row['content'], str)
                    for row in messages), 'Only retained text summary requests are supported')
        conversation = [{'role': row['role'], 'content': [{'type': 'text', 'text': row['content']}]}
                        for row in messages]
        rendered = template.render(messages=conversation, tools=None, documents=None,
                                   add_generation_prompt=True, enable_thinking=False, **tokenizer_config)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        return len(ids), ids
    checks = []
    def passed(name, condition):
        require(condition, name)
        checks.append(name)
    def rejected(name, operation):
        try:
            operation()
        except (ValueError, RuntimeError):
            checks.append(name)
        else:
            raise ValueError('Negative case unexpectedly passed: ' + name)
    passed('sealed_original_readout_SHA', candidate.basis.sha(READOUT) == READOUT_SHA)
    sealed = read(READOUT)
    passed('only_original_attempt0_earned', sealed['completed_indices'] == [0]
           and sealed['actual_real_rewards'] == [0.0] and sealed['all6_qualified'] is False)
    directory = JOB / 'worker/cycle/attempt1'
    trajectory = read(directory / 'trajectory.json')['messages']
    requests = rows(directory / 'context_requests.jsonl')
    summary_requests = [row for row in requests if row['kind'] == 'summary_chunk']
    source_begin, source_end = summary_requests[0]['source_begin'], summary_requests[0]['source_end']
    entries = trajectory[source_begin:source_end]
    original = candidate.payload(entries, source_begin)
    passed('exact_original_raw_payload_hash_and_coverage', all(
        row['source_sha256'] == hashlib.sha256(original.encode()).hexdigest()
        and row['source_chars'] == len(original)
        and row['chunk_text'] == original[row['chunk_start']:row['chunk_end']]
        and row['chunk_sha256'] == hashlib.sha256(row['chunk_text'].encode()).hexdigest()
        for row in summary_requests))
    local_parity = []
    for row in summary_requests:
        count, ids = tokenize(row['messages'])
        local_parity.append({'chunk_index': row['chunk_index'], 'attempt': row['attempt'],
                             'local_count': count, 'archived_count': row['input_tokens'],
                             'all_token_ids_equal': ids == row['input_token_ids'],
                             'first_difference': next(({'position': position, 'local_id': left, 'archived_id': right}
                                 for position, (left, right) in enumerate(zip(ids, row['input_token_ids']))
                                 if left != right), None)})
    if not all(row['all_token_ids_equal'] for row in local_parity):
        print(json.dumps({'tokenizer_parity_diagnostic': local_parity}))
    passed('all_ten_original_summary_token_ID_arrays_exact', len(local_parity) == 10
           and all(row['all_token_ids_equal'] for row in local_parity))
    prepared_request_checks = []
    for index in (0, 1):
        attempt = JOB / f'worker/cycle/attempt{index}'
        durable = read(attempt / 'trajectory.json')['messages']
        agent = [row for row in rows(attempt / 'context_requests.jsonl') if row['request_kind'] == 'agent']
        for row in agent:
            prepared_request_checks.append(prepare(durable[:row['full_message_count']]) == row['messages'])
    passed('all_fifteen_original_actor_working_prompts_match_actual_prepare',
           len(prepared_request_checks) == 15 and all(prepared_request_checks))
    projected = candidate.project(entries, prepare)
    expected = [{key: value for key, value in row.items() if key != 'extra'} for row in entries]
    passed('exact_all_non_extra_fields_preserved', projected == expected)
    before = candidate.digest(entries)
    candidate.project(entries, prepare)
    passed('raw_source_and_nested_extra_remain_unmutated', before == candidate.digest(entries))
    hostile = copy.deepcopy(entries)
    hostile[0]['unreviewed_transport_field'] = {'content': 'must never silently disappear'}
    rejected('unknown_top_level_message_field_rejected', lambda: candidate.project(hostile, prepare))
    rejected('lost_reasoning_field_rejected', lambda: candidate.project(entries,
             lambda values: [{key: value for key, value in row.items() if key not in ('extra', 'reasoning_content')}
                             for row in values]))
    rejected('lost_provider_fields_rejected', lambda: candidate.project(entries,
             lambda values: [{key: value for key, value in row.items() if key not in ('extra', 'provider_specific_fields')}
                             for row in values]))
    rejected('lost_tool_content_rejected', lambda: candidate.project(entries,
             lambda values: [{key: ('changed' if key == 'content' and row['role'] == 'tool' else value)
                              for key, value in row.items() if key != 'extra'} for row in values]))
    with_name = copy.deepcopy(entries)
    with_name[0]['name'] = 'must_conserve_exact_name'
    passed('known_name_field_preserved', candidate.project(with_name, prepare)[0]['name'] == with_name[0]['name'])
    original_context = candidate.basis.context_source()
    changed_context = candidate.context_source()
    passed('entire_original_context_inverse_exact_single_projection_seam',
           changed_context.replace(candidate.SEAM[1], candidate.SEAM[0]) == original_context)
    captured = []
    with tempfile.TemporaryDirectory(prefix='e2b-visible-summary-CPU-') as temporary:
        def context(query, suffix):
            output = Path(temporary) / suffix
            output.mkdir()
            manager = candidate.context_class()(model='e2b-density-sft-nonzero-v1',
                policy_base='gemma-4-E2B-it', summary_model='gemma-4-E2B-it',
                tokenize_base='http://127.0.0.1:1/v1', run_dir=output,
                task_id='fastapi_13786', rollout_id=summary_requests[0]['rollout_id'],
                checkpoint_id=sealed['common_policy']['policy_checkpoint'],
                summary_checkpoint_id=summary_requests[0]['checkpoint_id'], policy_precision='bf16',
                mode='summary', context=32768, max_output_tokens=512, threshold=16384,
                summary_max_tokens=512, temperature=1., top_p=1., seed=731732,
                tool_schema=None, prepare_messages=prepare, model_query=None,
                summary_query=query, lab_exact_ceiling=True)
            manager.tokenize = tokenize
            return manager, output
        def record_request(messages, *, max_tokens):
            captured.append({'messages': messages, 'max_tokens': max_tokens,
                             'input_tokens': tokenize(messages)[0], 'input_token_ids': tokenize(messages)[1]})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='CPU parser fixture; no model reply or episode reward.'), finish_reason='stop')],
                usage=SimpleNamespace(completion_tokens=12))
        manager, output = context(record_request, 'completed-parser-fixture')
        manager._summarize_incremental(trajectory[:source_end], entries,
                                      source_begin=source_begin, source_end=source_end)
        witness = rows(output / 'summary-projection-witness.jsonl')[0]
        events = rows(output / 'context_events.jsonl')
        passed('candidate_actual_payload_one_chunk_complete_coverage', len(captured) == 1
               and events[-1]['event'] == 'compaction' and events[-1]['chunks'] == 1
               and witness['projected_source_sha256'] == events[-1]['source_sha256']
               and manager.summary_cursor == source_end and manager.stats['summary_count'] == 1)
        length_calls = []
        def length_reply(messages, *, max_tokens):
            length_calls.append(max_tokens)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='fixture'),
                finish_reason='length')], usage=SimpleNamespace(completion_tokens=512))
        failed, failed_output = context(length_reply, 'failed-parser-fixture')
        rejected('both_length_replies_still_rejected_original_parser', lambda: failed._summarize_incremental(
            trajectory[:source_end], entries, source_begin=source_begin, source_end=source_end))
        passed('failed_summary_not_committed_and_original_retry_budget_unchanged',
               length_calls == [512, 512] and failed.summary == '' and failed.summary_cursor == 2
               and failed.stats['summary_count'] == 0)
    prefix_stats = read(JOB / 'worker/cycle/attempt0/context_stats.json')
    passed('earned_attempt0_has_no_summary_branch', prefix_stats['summary_count'] == 0
           and prefix_stats['summary_input_tokens'] == prefix_stats['summary_output_tokens'] == 0
           and prefix_stats['summary_seconds'] == 0 and prefix_stats['context_errors'] == [])
    event_rows = rows(directory / 'context_events.jsonl')
    accepted = [row for row in event_rows if row['event'] == 'summary_chunk_accepted']
    rejected_rows = [row for row in event_rows if row['event'] == 'summary_chunk_rejected']
    projected_text = candidate.payload(projected, source_begin)
    sources = [Path(__file__), Path(candidate.__file__), Path(candidate.basis.__file__), candidate.basis.CONTEXT,
               candidate.basis.RUNNER, *candidate.HELPERS, READOUT, JOB / 'receipt.json',
               directory / 'trajectory.json', directory / 'context_requests.jsonl',
               directory / 'context_events.jsonl', directory / 'context_stats.json',
               JOB / 'worker/cycle/attempt0/context_stats.json']
    sources += [tokenizer_path / name for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')]
    sources.append(compiler_source)
    sources += [ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/chat_utils.py',
                ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/renderers/hf.py']
    packet = {'schema': 'e2b_summary_visible_retained_request_replay_held_v1', 'default_off': True,
              'HTTP_or_GPU_execution_allowed': False, 'task_id': 'fastapi_13786', 'seed': 731732,
              'original_failed_request': summary_requests[-2], 'original_retry': summary_requests[-1],
              'candidate_original_context_algorithm_request': captured[0],
              'generation_contract': {'model': 'gemma-4-E2B-it', 'precision': 'bf16', 'max_tokens': 512,
                  'temperature': 1., 'top_p': 1., 'seed': 731732, 'enable_thinking': False},
              'source_raw_sha256': hashlib.sha256(original.encode()).hexdigest(),
              'source_projected_sha256': hashlib.sha256(projected_text.encode()).hexdigest(),
              'actual_model_reply_observed': False, 'parser_fixture_is_not_model_output': True,
              'density_or_reward_or_episode_qualification': False}
    write(args.replay_packet, packet)
    result = {'schema': 'e2b_next_TRAIN7_summary_failure_CPU_audit_v1', 'status': 'CPU_PROJECTION_AND_TOKENIZER_PARITY_PASS',
              'checks': checks, 'checks_passed': len(checks), 'source_sha256': {str(path): candidate.basis.sha(path) for path in sources},
              'retained_original_GPU_receipt': read(JOB / 'receipt.json'), 'sealed_original_readout': ref(READOUT),
              'original_failure': {'summary_stats': read(directory / 'context_stats.json'),
                  'raw_source_characters': len(original), 'raw_source_bytes': len(original.encode()),
                  'raw_source_sha256': hashlib.sha256(original.encode()).hexdigest(),
                  'accepted_chunks': len(accepted), 'rejected_requests': len(rejected_rows),
                  'accepted_characters': accepted[-1]['chunk_end'],
                  'failed_chunk_end': rejected_rows[-1]['chunk_id'],
                  'original_summary_contract_preserved_as_failed': True,
                  'no_terminal_episode_or_reward_for_attempt1': not (directory / 'e2b-episode.json').exists()},
              'projection': witness, 'candidate_input_tokens': captured[0]['input_tokens'],
              'candidate_source_chunks': len(captured), 'original_tokenizer_local_parity': local_parity,
              'model_visible_all_fields_conserved': True, 'candidate_auxiliary_input_protocol_changed': True,
              'old_attempt0_branch_semantic_identity': {'context_stats': prefix_stats,
                  'all_eight_actor_requests_match_actual_prepare': all(prepared_request_checks[:8]),
                  'sealed_record': sealed['records'][0]['record'],
                  'same_current_actor_epoch_claimed': False, 'reuse_requires_separate_root_prefix_admission': True},
              'RL_ideal_objective_token_masks_q_reduction_changed': False,
              'real_episode_or_training_quality_qualified': False, 'automatic_promotion': False,
              'replay_packet': ref(args.replay_packet),
              'next_decision': 'Root may admit one fresh remaining original seed1 collector under this explicitly distinct auxiliary-summary protocol; retain failed original, actual new q/masks/terminal episode and owned cleanup. No reward or training progress is synthesized.',
              'limits': {'episode_seconds': 120, 'max_steps': 8, 'actor_output_tokens': 512,
                         'summary_output_tokens': 512, 'context_tokens': 32768, 'learner_guard': 8192},
              'CPU': {'wall_seconds': time.monotonic()-started, 'affinity': sorted(os.sched_getaffinity(0)),
                      'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      'GPU_HTTP_Docker_calls': 0, 'Torch_imported': 'torch' in sys.modules}}
    require(result['CPU']['peak_RSS_bytes'] <= 2*2**30 and result['CPU']['wall_seconds'] <= 110,
            'CPU resource cap exceeded')
    write(args.output, result)
    print(json.dumps({'status': result['status'], 'checks_passed': len(checks),
                      'raw_characters': len(original), 'projected_characters': len(projected_text),
                      'candidate_input_tokens': captured[0]['input_tokens'], 'CPU': result['CPU']}))
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
