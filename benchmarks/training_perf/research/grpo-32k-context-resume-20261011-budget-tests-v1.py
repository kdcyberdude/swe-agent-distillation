"""Stdlib-only tests execute the pinned actual ContextManager source fork."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
path = HERE / 'grpo-32k-context-resume-20261011-budget-fork-v1.py'
spec = importlib.util.spec_from_file_location('budget_fork', path)
fork = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fork)
ContextManager, namespace = fork.context_class()
checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


with tempfile.TemporaryDirectory(prefix='grpo32k-source-test-') as temp:
    root = Path(temp)
    dispatched = []
    tokenized = []
    malformed = False

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        tokenized.append(payload)
        # Deterministic mock of endpoint rendering, including per-message special
        # tokens, tool schema, tool-call JSON and template options. Not a real tokenizer.
        rendered = '<template>' + ''.join('<role>' + m['role'] + '</role>' + m.get('content', '')
                   + json.dumps(m.get('tool_calls', []), sort_keys=True) for m in payload['messages'])
        rendered += json.dumps(payload.get('tools', []), sort_keys=True)
        rendered += json.dumps(payload.get('chat_template_kwargs', {}), sort_keys=True)
        ids = [ord(c) for c in rendered]
        result = {'tokens': ids, 'count': len(ids) + int(malformed)}
        class Response:
            def __enter__(self):
                import io
                return io.StringIO(json.dumps(result))
            def __exit__(self, *args):
                pass
        return Response()

    namespace['urlopen'] = fake_urlopen

    def model_query(messages, max_tokens):
        dispatched.append((copy.deepcopy(messages), max_tokens))
        return {'mock': True}

    def summary_query(messages, max_tokens):
        return NS(usage=NS(completion_tokens=min(16, max_tokens)),
                  choices=[NS(message=NS(content='Progress retained; next action is pending.'), finish_reason='stop')])

    def manager(name, requested=16384, mode='append', threshold=32768):
        out = root / name
        out.mkdir()
        return ContextManager(model='same-model', tokenize_base='http://mock/v1', run_dir=out,
            mode=mode, context=32768, max_output_tokens=requested, threshold=threshold,
            summary_max_tokens=512, temperature=0.6, top_p=0.95, seed=731731,
            tool_schema={'type': 'function', 'function': {'name': 'bash'}},
            prepare_messages=copy.deepcopy, model_query=model_query, summary_query=summary_query,
            lab_exact_ceiling=True)

    def sized(cm, length):
        full = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': ''}]
        baseline, _ = cm.tokenize(full, tools=True)
        full[1]['content'] = 'x' * (length - baseline)
        assert cm.tokenize(full, tools=True)[0] == length
        return full

    def records(cm, filename):
        p = cm.run_dir / filename
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    for prompt, requested, expected in [(16384, 16384, 16384), (32767, 512, 1), (1000, 512, 512)]:
        cm = manager('boundary' + str(prompt), requested)
        cm.query(sized(cm, prompt))
        row = records(cm, 'context_requests.jsonl')[-1]
        check(f'combined_{prompt}_plus_{expected}', row['max_tokens'] == expected and
              row['input_tokens'] == len(row['input_token_ids']) == prompt and
              row['combined_reserved_tokens'] == prompt + expected <= 32768)
        check(f'sampler_preserved_{prompt}', row['seed'] == 731731 and row['temperature'] == 0.6 and row['top_p'] == 0.95)

    for count in (32768, 32769):
        cm = manager('reject' + str(count))
        before = len(dispatched)
        try:
            cm.query(sized(cm, count))
        except RuntimeError as exc:
            check(f'full_or_overflow_{count}_requires_compaction', 'compaction' in str(exc) and len(dispatched) == before)
        else:
            raise AssertionError('Invalid request was dispatched')
        check(f'compaction_ledger_{count}', records(cm, 'context_events.jsonl')[-1]['event'] == 'compaction_required')

    cm = manager('multi', 512)
    full = sized(cm, 1000)
    cm.query(full)
    full.extend([{'role': 'assistant', 'content': 'Inspect file', 'tool_calls':
                  [{'id': 'call1', 'function': {'name': 'bash', 'arguments': '{"command":"cat a"}'}}]},
                 {'role': 'tool', 'tool_call_id': 'call1', 'content': 'file contents'}])
    original = copy.deepcopy(full)
    count, ids = cm.tokenize(full, tools=True)
    cm.query(full)
    row = records(cm, 'context_requests.jsonl')[-1]
    check('multiturn_rerenders_tools_and_specials', row['input_token_ids'] == ids and row['input_tokens'] == count > 1000)
    check('durable_trajectory_unchanged', full == original)
    check('tool_schema_sent_to_tokenize', tokenized[-1]['tools'] == [cm.tool_schema])

    cm = manager('fallback', 512, mode='recent', threshold=100000)
    full = sized(cm, 1000) + [{'role': 'assistant', 'content': 'read'},
                            {'role': 'tool', 'tool_call_id': 'large', 'content': 'z' * 40000}]
    original = copy.deepcopy(full)
    cm.query(full)
    events = records(cm, 'context_events.jsonl')
    check('fallback_truncation_explicit', any(e['event'] == 'working_prompt_truncation' and
          e['observation_chars'] == 4000 and e['source_sha256'] != e['working_sha256'] for e in events))
    check('fallback_original_retained', full == original)
    row = records(cm, 'context_requests.jsonl')[-1]
    check('fallback_rerendered_budget', row['input_tokens'] == len(row['input_token_ids']) and row['combined_reserved_tokens'] <= 32768)

    cm = manager('summary', 512, mode='summary', threshold=1500)
    full = sized(cm, 1000) + [{'role': 'assistant', 'content': 'read'},
                            {'role': 'tool', 'tool_call_id': 'summary', 'content': 'z' * 33000}]
    original = copy.deepcopy(full)
    cm.query(full)
    rows = records(cm, 'context_requests.jsonl')
    chunks = [r for r in rows if r['kind'] == 'summary_chunk']
    check('actual_incremental_summary_compacts', bool(chunks) and cm.stats['summary_count'] == 1 and full == original)
    check('summary_exact_combined_budgets', all(r['input_tokens'] == len(r['input_token_ids']) and
          r['combined_reserved_tokens'] <= 32768 for r in chunks))
    check('summary_template_options_sent', any(p.get('chat_template_kwargs') == {'enable_thinking': False} for p in tokenized))
    check('summary_source_hash_ledger', any(e['event'] == 'compaction' and e.get('source_sha256')
          for e in records(cm, 'context_events.jsonl')))

    malformed = True
    try:
        cm.tokenize(full, tools=True)
    except RuntimeError:
        check('mismatched_native_count_rejected', True)
    else:
        raise AssertionError('Malformed exact token count accepted')

check('no_framework_imported', 'torch' not in sys.modules)
code, receipt = fork.source_fork()
check('exact_inverse_source_patch', receipt['exact_inverse_passed'])
result = {'status': 'PASS', 'checks': checks, 'check_count': len(checks),
          'fork_sha256': receipt['fork_sha256'], 'contract_sha256': receipt['contract_sha256'],
          'source_sha256': receipt['source_sha256'], 'native_runtime_qualified': False,
          'learner_32K_qualified': False, 'framework_GPU_weights_AP_queue_actions': 0,
          'scope': 'actual source fork with mocked endpoint rendering; no actual native tokenization/dispatch'}
(HERE / 'grpo-32k-context-resume-20261011-budget-tests-v1.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
