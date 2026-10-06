"""Add only the installed auto-tool rewrite of a cap-limited native length.

Durable HTTP/native records are unchanged. The old token/density validator sees
the native reason in a private response copy; both raw reasons remain returned.
"""
from types import FunctionType

import live_sampler_binding_v1 as previous
import vllm30_v2_capture_tap_v2 as tap


def cap_limited_auto_tool_rewrite(request_body, response, steps, native_finish_reason):
    choices = response.get('choices') if isinstance(response, dict) else None
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else {}
    if native_finish_reason != 'length' or choice.get('finish_reason') != 'tool_calls':
        return False
    tools = request_body.get('tools')
    calls = (choice.get('message') or {}).get('tool_calls')
    cap = request_body.get('max_tokens')
    names = {(tool.get('function') or {}).get('name') for tool in tools or []
             if isinstance(tool, dict) and tool.get('type') == 'function'}
    previous.require(('tool_choice' not in request_body or request_body['tool_choice'] == 'auto')
        and isinstance(tools, list) and bool(tools) and bool(names)
        and isinstance(calls, list) and bool(calls)
        and all(isinstance(call, dict) and call.get('type') == 'function'
                and isinstance(call.get('id'), str) and call['id']
                and isinstance(call.get('function'), dict)
                and call['function'].get('name') in names
                and isinstance(call['function'].get('arguments'), str) for call in calls)
        and type(cap) is int and 0 < cap <= 2048 and len(steps) == cap
        and len(choice.get('token_ids') or []) == cap
        and (response.get('usage') or {}).get('completion_tokens') == cap
        and choice.get('stop_reason') is None,
        'unproven native length to auto-tool HTTP reason rewrite')
    return True


def bind_http_completion(*, request_id, steps, request_body, response, http_status, native_finish_reason):
    rewritten = cap_limited_auto_tool_rewrite(request_body, response, steps, native_finish_reason)
    verified = response
    if rewritten:
        verified = {**response, 'choices': [{**response['choices'][0], 'finish_reason': native_finish_reason}]}
    result = previous.bind_http_completion(request_id=request_id, steps=steps,
        request_body=request_body, response=verified, http_status=http_status,
        native_finish_reason=native_finish_reason)
    if rewritten:
        result = {**result, 'http_finish_reason': response['choices'][0]['finish_reason'],
            'terminal_reason_mapping': {'kind': 'cap_limited_native_length_to_auto_tool_calls',
                'native_finish_reason': native_finish_reason, 'http_finish_reason': 'tool_calls',
                'max_tokens': request_body['max_tokens'], 'native_stop_reclassified': False}}
    return result


_original_join = FunctionType(tap.bind_captured_completion.__code__,
    {**tap.__dict__, 'bind_http_completion': bind_http_completion})


def bind_captured_completion(*, steps, terminal, request_body, response, http_status):
    if cap_limited_auto_tool_rewrite(request_body, response, steps, terminal.get('finish_reason')):
        previous.require(terminal.get('stop_reason') is None
                         and len(terminal.get('generated_token_ids') or []) == request_body['max_tokens'],
                         'cap-limited native terminal length or stop differs')
    return _original_join(steps=steps, terminal=terminal, request_body=request_body,
                          response=response, http_status=http_status)
