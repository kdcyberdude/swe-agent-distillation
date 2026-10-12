"""Pure source routes and body/rendered-prompt joins; no running-source install."""
import ast
import copy
import hashlib
import json
import re


def require(test, message):
    if not test:
        raise ValueError(message)


def http_tree(original):
    """Add one diagnostic marker before the original classified HTTP send."""
    tree=copy.deepcopy(original);seams=0
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name=='captured_send':
            for index,item in enumerate(node.body):
                if isinstance(item,ast.AugAssign) and ast.unparse(item)=='ordinal += 1':
                    node.body[index+1:index+1]=ast.parse('_trace_original_http_phase(row, body)').body
                    seams+=1;break
    require(seams==1,'One original classified body-before-send seam')
    inverse=copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.FunctionDef) and node.name=='captured_send':
            node.body=[item for item in node.body if ast.unparse(item)!='_trace_original_http_phase(row, body)']
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),'Whole HTTP source inverse')
    return ast.fix_missing_locations(tree)


def serving_tree(original):
    """Observe existing rendered IDs; no retokenization, header or body change."""
    tree=copy.deepcopy(original);seams=0
    for function in ast.walk(tree):
        if isinstance(function,ast.AsyncFunctionDef) and function.name=='_create_chat_completion':
            for node in ast.walk(function):
                if isinstance(node,ast.For):
                    for index,item in enumerate(node.body):
                        if ast.unparse(item)=='prompt_token_ids = self._extract_prompt_components(engine_input).token_ids':
                            node.body[index+1:index+1]=ast.parse(
                                'await _trace_original_rendered_prompt(raw_request, request_id, prompt_token_ids, len(engine_inputs))').body
                            seams+=1;break
    require(seams==1,'One original rendered prompt-before-engine seam')
    inverse=copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.For):
            node.body=[item for item in node.body if ast.unparse(item)!=
                'await _trace_original_rendered_prompt(raw_request, request_id, prompt_token_ids, len(engine_inputs))']
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),'Whole native serving source inverse')
    return ast.fix_missing_locations(tree)


def phase_marker(row, body, authority):
    if row['request_kind']!='agent':
        return None
    require(len(body)<=8*2**20 and row['request_body_sha256']==hashlib.sha256(body).hexdigest(), 'Exact original classified HTTP bytes')
    parsed=json.loads(body)
    require(parsed['model']==authority['model'] and parsed['max_tokens']==2048
            and parsed.get('n',1)==1 and parsed.get('stream') is False,
            'Original one-choice ACTING request, capacity alone is insufficient')
    require(row['proxy_upstream_endpoint']==authority['acting_base_url'], 'Original owned ACTING transport')
    return dict(schema='grpo31_v5_original_ACTING_HTTP_phase_v1',request_kind='agent',
        actor_id=authority['actor_id'],invocation_id=authority['invocation_id'],
        original_source_producer_sha256=authority['original_HTTP_producer_sha256'],
        HTTP_body_sha256=row['request_body_sha256'],HTTP_ordinal=row['ordinal'],
        original_phase_verified=True,episode_pid=row['pid'])


def rendered_selection(marker, body, prompt_ids, external_id, authority, engine_input_count):
    require(marker['schema']=='grpo31_v5_original_ACTING_HTTP_phase_v1'
            and marker['original_phase_verified'] is True and marker['request_kind']=='agent'
            and marker['actor_id']==authority['actor_id'] and marker['invocation_id']==authority['invocation_id']
            and marker['original_source_producer_sha256']==authority['original_HTTP_producer_sha256']
            and hashlib.sha256(body).hexdigest()==marker['HTTP_body_sha256'],
            'Actual server body joins original phase and same owned epoch')
    require(engine_input_count==1 and 0<len(prompt_ids)<=32768
            and all(type(token) is int and token>=0 for token in prompt_ids)
            and re.fullmatch(r'chatcmpl-[A-Za-z0-9_-]+',external_id), 'Actual original single rendered text prompt')
    return dict(schema='grpo31_v5_original_ACTING_selection_v1',actor_id=marker['actor_id'],
        invocation_id=marker['invocation_id'],original_ACTING_phase_verified=True,
        original_source_producer_sha256=marker['original_source_producer_sha256'],
        HTTP_body_sha256=marker['HTTP_body_sha256'],HTTP_ordinal=marker['HTTP_ordinal'],
        prompt_sha256=hashlib.sha256(json.dumps(prompt_ids,separators=(',',':')).encode()).hexdigest(),
        prompt_token_count=len(prompt_ids),external_request_id=external_id,
        selection_scope='Already rendered original server IDs, not a repeated tokenizer request')


def native_request_matches(selection, native_id):
    return re.fullmatch(re.escape(selection['external_request_id'])+r'-[0-9a-f]{8}',native_id) is not None


def registered_overlay_tree(original):
    """Add the source-pinned external/native ID join before v2 selects its range."""
    tree=copy.deepcopy(original);seams=0;before=None
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and ast.unparse(node.test)==(
            "actual['prompt_sha256'] == selected['prompt_sha256'] and actual['prompt_token_count'] == selected['prompt_token_count']"):
            before=copy.deepcopy(node.test)
            node.test.values.append(ast.parse('_trace_native_request_matches(selected, request.req_id)',mode='eval').body)
            seams+=1
    require(seams==1,'One original range-selection seam; frozen v2 itself remains unchanged')
    inverse=copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if (isinstance(node,ast.If) and isinstance(node.test,ast.BoolOp) and node.test.values
                and ast.unparse(node.test.values[-1])=='_trace_native_request_matches(selected, request.req_id)'):
            node.test=before
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),'Whole v2 observer inverse after ID guard removal')
    return ast.fix_missing_locations(tree)
