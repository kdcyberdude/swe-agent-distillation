"""Prospective E2B actor entry recording engine terminals before tool parsing.

The original iterator, response renderer and scheduler remain unchanged. The
parent supplies a fresh capture directory and owns the local actor lifetime.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import re

SERVING_SHA = 'ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92'


def terminal_row(result, *, request_id, model_name):
    if not result.finished:
        return None
    if not re.fullmatch(r'chatcmpl-e2b-[a-zA-Z0-9_-]+', request_id) or len(result.outputs) != 1:
        raise ValueError('One explicitly bound E2B request required')
    choice = result.outputs[0]
    return {'kind': 'e2b_actual_engine_terminal_v1', 'API_server_pid': os.getpid(),
        'request_id': request_id, 'engine_request_id': result.request_id, 'model': model_name,
        'finished': result.finished, 'choice_index': choice.index,
        'prompt_token_ids': list(result.prompt_token_ids), 'token_ids': list(choice.token_ids),
        'finish_reason': choice.finish_reason, 'stop_reason': choice.stop_reason,
        'serving_source_sha256': SERVING_SHA,
        'observer_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Actual final engine output before original tool/reasoning response parsing; not inferred from HTTP tool_calls'}


def install(cls, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original = cls.chat_completion_full_generator
    signature = inspect.signature(original)
    if not {'self', 'request', 'result_generator', 'request_id', 'model_name'} <= set(signature.parameters):
        raise ValueError('Original chat generator interface changed')

    async def observed(self, *args, **kwargs):
        binding = signature.bind(self, *args, **kwargs)
        request_id, model_name = binding.arguments['request_id'], binding.arguments['model_name']
        original_results = binding.arguments['result_generator']
        if not request_id.startswith('chatcmpl-e2b-'):
            return await original(*binding.args, **binding.kwargs)

        async def results():
            async for result in original_results:
                row = terminal_row(result, request_id=request_id, model_name=model_name)
                if row is not None:
                    with (output / (request_id + '.json')).open('x') as stream:
                        json.dump(row, stream, indent=2, allow_nan=False)
                        stream.write('\n')
                yield result

        binding.arguments['result_generator'] = results()
        return await original(*binding.args, **binding.kwargs)

    cls.chat_completion_full_generator = observed
    return original


def main():
    import vllm.entrypoints.openai.chat_completion.serving as serving
    if hashlib.sha256(Path(serving.__file__).read_bytes()).hexdigest() != SERVING_SHA:
        raise ValueError('Pinned original chat renderer changed')
    install(serving.OpenAIServingChat, os.environ['E2B_ACTOR_TERMINAL_DIR'])
    from vllm.entrypoints.cli.main import main as original_main
    original_main()


if __name__ == '__main__':
    main()
