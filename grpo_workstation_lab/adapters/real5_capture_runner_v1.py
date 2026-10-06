"""Keep frozen compactor requests compatible with strict neutral raw capture."""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
MODEL = 'hosted_vllm/gemma-4-31b-it-qat-w4a16-ct'


def capture_request(kwargs):
    if kwargs.get('model') != MODEL:
        raise ValueError('Exact local K6 model required')
    if kwargs.get('logprobs') is True:
        return kwargs, 'agent'
    if ('logprobs' in kwargs or 'top_logprobs' in kwargs
            or kwargs.get('temperature') != 1 or kwargs.get('top_p') != 1
            or kwargs.get('extra_body') != {'chat_template_kwargs': {'enable_thinking': False}}):
        raise ValueError('Unrecognized uncaptured request; frozen compactor shape required')
    return {**kwargs, 'logprobs': True, 'top_logprobs': 0, 'extra_body': {
        **kwargs['extra_body'], 'top_k': 0, 'return_token_ids': True,
        'return_tokens_as_token_ids': True}}, 'frozen_compactor'


def main():
    if (os.environ.get('GRPO_LAB_BOUNDED_DOCKER') != '1'
            or os.environ.get('GRPO_LAB_EXACT_CONTEXT') != '1'
            or '--capture-training-data' not in sys.argv):
        raise RuntimeError('Bounded exact-context K6 capture invocation required')
    run_dir = Path(sys.argv[sys.argv.index('--output-dir') + 1]).resolve()
    import litellm
    completion = litellm.completion

    def captured_completion(*args, **kwargs):
        if args:
            raise ValueError('Keyword-only pinned runner completion required')
        request, role = capture_request(kwargs)
        response = completion(**request)
        if role == 'frozen_compactor':
            raw = response.model_dump() if hasattr(response, 'model_dump') else dict(response)
            row = {'request_kind': role, 'learning_actions': False,
                'request': {key: request[key] for key in (
                    'model', 'messages', 'max_tokens', 'temperature', 'top_p', 'seed',
                    'logprobs', 'top_logprobs', 'extra_body') if key in request},
                'response': raw}
            with (run_dir / 'frozen_compactor_raw_calls.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
        return response

    litellm.completion = captured_completion
    entry = ROOT / 'benchmarks/run_one.py'
    sys.path.insert(0, str(entry.parent))
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
