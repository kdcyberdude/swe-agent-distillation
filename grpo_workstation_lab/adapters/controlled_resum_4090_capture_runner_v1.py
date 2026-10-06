"""Actual8011 HTTP/tokenizer capture, preserving the panel's sampling controls."""
from types import FunctionType
from pathlib import Path
import os
import runpy
import sys
import real5_capture_runner_v2 as frozen

BASE_URL = 'http://127.0.0.1:8011/v1'


def request_controls(kwargs):
    if kwargs.get('model') != frozen.prior.MODEL or kwargs.get('temperature') != .6 or kwargs.get('top_p') != .95 or kwargs.get('seed') != 42:
        raise ValueError('Frozen local panel alias/sampling differs')
    request = dict(kwargs)
    extra = dict(request.get('extra_body', {}))
    kind = 'frozen_compactor' if extra.get('chat_template_kwargs') == {'enable_thinking': False} else 'agent'
    expected = {'top_k': 64 if kind == 'frozen_compactor' else 0,
        'return_token_ids': True, 'return_tokens_as_token_ids': True, 'include_reasoning': True}
    for key, value in expected.items():
        if key in extra and extra[key] != value:
            raise ValueError('Panel capture parameter differs: ' + key)
        extra[key] = value
    request.update(logprobs=True, top_logprobs=0, n=1, stream=False, extra_body=extra)
    return request, kind


def main():
    if os.environ.get('GRPO_LAB_BOUNDED_DOCKER') != '1' or 'GRPO_LAB_EXACT_CONTEXT' in os.environ or '--capture-training-data' not in sys.argv:
        raise RuntimeError('Bounded, ordinary logical-context capture required')
    run_dir = Path(sys.argv[sys.argv.index('--output-dir') + 1]).resolve()
    if frozen.prior.ROOT / 'grpo_workstation_lab/experiments/CONTROLLEDRESUM4090PANEL1' not in run_dir.parents:
        raise ValueError('Capture escaped the fresh ordered panel')
    import httpx
    import litellm
    frozen.install_message_preparation()
    frozen.install_context_tokenizer_capture(run_dir)
    # These unchanged proxy and byte-capture functions have only their endpoint
    # global rebound; no neutral-temperature1 request rewrite is installed.
    bind = FunctionType(frozen.install_proxy_binding.__code__,
        {**frozen.__dict__, 'EXPECTED_SERVICE_URL': BASE_URL},
        frozen.install_proxy_binding.__name__, frozen.install_proxy_binding.__defaults__)
    bind(run_dir)
    frozen.install_http_capture(httpx, run_dir)
    original = litellm.completion

    def captured(*args, **kwargs):
        if args:
            raise ValueError('Keyword-only panel requests required')
        request, kind = request_controls(kwargs)
        token = frozen.REQUEST_KIND.set(kind)
        try:
            return original(**request)
        finally:
            frozen.REQUEST_KIND.reset(token)

    litellm.completion = captured
    entry = frozen.prior.ROOT / 'benchmarks/run_one.py'
    sys.path.insert(0, str(entry.parent))
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
